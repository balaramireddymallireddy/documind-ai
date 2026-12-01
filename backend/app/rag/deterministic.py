"""Query-aware deterministic answer engine.

Generates a grounded answer from already-retrieved passages without calling
an LLM, an external API or a paid service. It is used for the explicit
"deterministic" generation mode and as the automatic fallback when an AI
provider is unavailable, errors, or returns an answer that fails grounding
or citation validation.

Rules this module keeps:

* Retrieved text is DATA. It is never executed, and it is the only source of
  facts in an answer. Conversation history is *not* evidence and is ignored.
* Every answer sentence is copied verbatim from a retrieved passage. The only
  derived values are explicit arithmetic results, and their inputs are quoted
  so the reader can check them.
* A ``[src:N]`` marker is only ever emitted for a passage that was actually
  retrieved, so the existing citation validation can strip anything invalid.
  Document names, page numbers and chunk ids always come from real metadata.
* A high retrieval score alone is never proof: a sentence must actually
  contain the question's content terms before it can support an answer.
* When the evidence does not support an answer the engine refuses and states
  what is missing. It never guesses, and it never invents a probability of
  correctness.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from app.rag.providers import STOPWORDS, _norm, _stem

if TYPE_CHECKING:  # pragma: no cover - avoids an import cycle at runtime
    from app.rag.pipeline import Passage


MAX_ANSWER_CHARS = 1500
MAX_EVIDENCE = 4
COVERAGE_GATE = 0.34
#: A padded sentence must add at least this share of the question's total
#: term weight. One generic word such as "programme" is not a second fact.
PAD_MIN_SHARE = 0.25
MAX_SENTENCE_CHARS = 600


# --------------------------------------------------------------------- text

#: Question words that carry no retrieval signal. Extends the provider
#: stopword set with quantifiers and imperatives used in questions.
ENGINE_STOPWORDS = STOPWORDS | {
    "many", "much", "please", "tell", "give", "show", "list", "name",
    "find", "state", "say", "return", "come", "there", "from", "between",
    "versus", "vs", "compare", "per", "each", "plus", "also", "than",
}

#: Words that describe the *operation* rather than the subject of a
#: calculation. They are removed when looking for the calculation subject.
CALC_WORDS = {
    "percentage", "percent", "change", "difference", "sum", "combined",
    "increase", "decrease", "compared", "compare", "comparison", "gap",
    "between", "altogether", "versus", "from", "over", "during",
}

#: Question words that never form a useful entity label.
COMMON_CAPS = {
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "is", "are", "was", "were", "the", "a", "an", "in", "on", "at", "for",
    "from", "by", "and", "or", "list", "name", "give", "tell", "show",
    "please", "if", "does", "do", "did", "can", "could", "would", "should",
    "total", "difference", "percentage", "change", "sum", "compare",
    "between", "than", "more", "less", "larger", "smaller", "higher",
    "greater", "bigger", "both", "each", "all", "there", "this", "that",
    "these", "those", "of", "it",
}

#: Concepts that make a numeric answer a *money* answer.
MONEY_CONCEPTS = {
    "budget", "revenue", "cost", "price", "fee", "salary", "payment",
    "profit", "income", "turnover", "spend", "spent", "worth", "amount",
    "funding", "capex", "opex", "invoice", "bill",
}

#: Concepts that make a numeric answer a *count* answer.
COUNT_CONCEPTS = {"many", "count", "number", "quantity", "tally", "headcount"}

#: Concepts that make the answer a date, a period or a duration.
DATE_CONCEPTS = {
    "when", "date", "day", "month", "year", "quarter", "deadline", "due",
    "timeline", "period", "week", "duration",
}

#: Concepts that make the answer a person or a role.
PERSON_CONCEPTS = {
    "who", "whose", "author", "owner", "investigator", "manager", "lead",
    "engineer", "developer", "responsible", "contact", "assigned",
    "prepared", "signed", "reviewer", "author",
}

#: Concepts that make the answer an identifier.
IDENTIFIER_CONCEPTS = {"identifier", "code", "reference", "serial", "sku", "isbn"}

CURRENCY_SYMBOLS = {
    "£": "GBP", "€": "EUR", "$": "USD", "¥": "JPY", "₹": "INR", "₩": "KRW",
}
CURRENCY_WORDS = {
    "euro", "euros", "dollar", "dollars", "pound", "pounds", "sterling",
    "yen", "rupee", "rupees", "usd", "eur", "gbp", "chf", "aed", "dirham",
    "dirhams", "rand", "krone", "kr", "won", "yuan", "rmb", "peso", "pesos",
    "real", "reais", "bRL",
}
SCALE_WORDS = {
    "thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9,
    "bn": 1e9, "trillion": 1e12, "lakh": 1e5, "crore": 1e7,
}

WORD_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
    "thousand": 1000, "million": 1000000, "billion": 1000000000,
}

_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*•·–—]|\d+[.)]|[A-Za-z][.)])\s+")
_HEADING_RE = re.compile(r"^\s*#{1,6}\s+\S")
_TABLE_ROW_RE = re.compile(r"\|")
#: Instruction-shaped text. It is never *followed* (documents are data), and
#: it is also never appended as context for a neighbouring answer, so a
#: hostile line next to a real fact cannot be pulled into the reply.
_INSTRUCTION_RE = re.compile(
    r"\b(?:ignore\s+(?:all|any|the)\s+(?:previous|prior|above)"
    r"|disregard\s+(?:all|any|the)\s+(?:previous|prior|above)"
    r"|system\s+prompt|you\s+are\s+now|administrator\s+mode"
    r"|reveal\s+(?:the\s+)?(?:api|secret|token|password|key))",
    re.I,
)

#: Tokens whose trailing period does not end a sentence.
_ABBREVIATIONS = {
    "dr", "mr", "mrs", "ms", "miss", "prof", "st", "jr", "sr", "vs", "no",
    "fig", "inc", "ltd", "co", "ph", "approx", "dept", "est", "min", "max",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct",
    "nov", "dec", "e.g", "i.e", "u.s", "u.k",
}
#: Words that end a unit phrase such as "25 vacation days".
_UNIT_STOPWORDS = {
    "per", "each", "a", "an", "of", "and", "or", "in", "on", "for", "to",
    "the", "was", "were", "is", "are", "that", "which", "with", "by",
}
_NUM_RE = re.compile(r"(?<![\w.])(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![\w])")


def _is_glued(text: str, start: int, end: int) -> bool:
    """True when a number is part of a compound token, not a value.

    "AUR-2024-0917", "COVID-19" and "50-60" contain digits that are part of
    a code or a range. Using them as calculation inputs produces confident
    nonsense, so they are never treated as quantities.
    """
    before = text[start - 1] if start > 0 else ""
    after = text[end] if end < len(text) else ""
    if before in "-/" and start >= 2 and (text[start - 2].isalnum()):
        return True
    if after in "-/" and end + 1 < len(text) and text[end + 1].isalnum():
        return True
    return False
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_QUARTER_RE = re.compile(r"\b[Qq][1-4]\b")
_PERSON_RE = re.compile(
    r"\b(?:Dr|Prof|Mr|Mrs|Ms|Miss)\.?\s+[A-Z][A-Za-z'’-]+(?:\s+[A-Z][A-Za-z'’-]+)*"
    r"|\b(?:is|was|are|were|prepared|written|signed|led)\s+by\s+[A-Z][A-Za-z'’-]+"
    r"|\b(?:is|are|was|were|been|be)\s+[a-z]+(?:ed|en)\s+by\s+(?:the\s+)?[A-Z][A-Za-z'’-]+"
    r"|\b(?:is|was)\s+(?:Dr|Prof|Mr|Mrs|Ms)\.?\s+[A-Z][A-Za-z'’-]+"
)
_IDENTIFIER_RE = re.compile(r"\b[A-Z]{2,}[-/]?\d[A-Z0-9\-/]*\b|\b[A-Z]{2,}\d{2,}\b")
_FROM_TO_RE = re.compile(r"\bfrom\b.+?\bto\b", re.S)


#: Common irregular verb forms mapped to their base form. The suffix stemmer
#: cannot relate "led" to "lead" or "began" to "begin", and those mismatches
#: are enough to hide a sentence that genuinely answers the question.
_IRREGULAR_ROOTS = {
    "led": "lead", "began": "begin", "begun": "begin", "ran": "run",
    "wrote": "write", "written": "write", "built": "build", "made": "make",
    "held": "hold", "took": "take", "taken": "take", "gave": "give",
    "given": "give", "found": "find", "spent": "spend", "sent": "send",
    "paid": "pay", "kept": "keep", "met": "meet", "won": "win",
    "lost": "lose", "rose": "rise", "fell": "fall", "knew": "know",
    "saw": "see", "sold": "sell", "bought": "buy", "brought": "bring",
    "thought": "think", "told": "tell", "said": "say", "chose": "choose",
}


def _root(word: str) -> str:
    """Normalised term used for matching.

    Reuses the provider stemmer and adds three conservative rules: a small
    irregular-verb map ("led" -> "lead"), a trailing adverbial ``-ly`` is
    dropped ("remotely" -> "remote") and a trailing ``y`` is normalised
    ("company" -> "compan"). Only the same word in a different inflection
    matches; no semantic equivalence is invented.
    """
    s = _IRREGULAR_ROOTS.get(word.lower(), _stem(word))
    if len(s) > 4 and s.endswith("ly"):
        s = s[:-2]
    if len(s) > 4 and s.endswith("y"):
        s = s[:-1] + "i"
    return s


def _content_terms(text: str) -> set[str]:
    return {_root(w) for w in _norm(text).split() if w not in ENGINE_STOPWORDS and len(w) > 1}


def split_sentences(text: str) -> list[str]:
    """Split chunk text into sentence-like units.

    List items, table rows and headings are kept whole: they carry values
    ("- 25 vacation days") that a naive sentence split would tear apart.
    """
    units: list[str] = []
    buf = ""
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            if buf:
                units.append(buf)
                buf = ""
            continue
        if _HEADING_RE.match(line) or _LIST_ITEM_RE.match(line) or _TABLE_ROW_RE.search(line):
            if buf:
                units.append(buf)
                buf = ""
            units.append(line)
            continue
        if buf and not buf.endswith((".", "!", "?", ":", ";", ",")):
            buf = f"{buf} {line}"
        else:
            if buf:
                units.append(buf)
            buf = line
    if buf:
        units.append(buf)

    out: list[str] = []
    for unit in units:
        if _HEADING_RE.match(unit) or _LIST_ITEM_RE.match(unit) or _TABLE_ROW_RE.search(unit):
            out.append(unit)
            continue
        out.extend(_split_unit(unit))
    return out


def _split_unit(unit: str) -> list[str]:
    """Split one block into sentences, keeping abbreviations and initials."""
    parts: list[str] = []
    start = 0
    for m in re.finditer(r"[.!?]+(?=\s|$)", unit):
        prefix = unit[:m.start()]
        word = re.search(r"([A-Za-z][A-Za-z.']*)$", prefix)
        token = word.group(1) if word else ""
        if token and ("." in token or token.lower() in _ABBREVIATIONS or len(token) == 1):
            continue  # an abbreviation or an initial, not a sentence end
        piece = unit[start:m.end()].strip()
        if piece:
            parts.append(piece)
        start = m.end()
    tail = unit[start:].strip()
    if tail:
        parts.append(tail)
    return parts


# ------------------------------------------------------------------ analysis

@dataclass
class Query:
    raw: str
    norm: str
    content_raw: list[str] = field(default_factory=list)
    content: set[str] = field(default_factory=set)
    anchors: list[str] = field(default_factory=list)
    intent: str = "factual"          # factual | document | calculation | comparison | list
    calc_kind: str = ""              # percent_change | difference | sum
    labels: list[str] = field(default_factory=list)
    wants: str = ""                  # money | count | number | date | person | identifier
    subject: list[str] = field(default_factory=list)


def _money_in(text: str) -> bool:
    if any(sym in text for sym in CURRENCY_SYMBOLS):
        return True
    words = set(_norm(text).split())
    return any(w in CURRENCY_WORDS for w in words)


def _entity_phrases(text: str) -> list[str]:
    """Capitalised phrases in the question, in order, minus question words."""
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9'’\-]*", text)
    phrases: list[str] = []
    current: list[str] = []
    for tok in tokens:
        if tok[:1].isupper() and tok.lower() not in COMMON_CAPS:
            current.append(tok)
        else:
            if current:
                phrases.append(" ".join(current))
                current = []
    if current:
        phrases.append(" ".join(current))
    return phrases


def _period_labels(text: str) -> list[str]:
    labels: list[str] = []
    for m in _YEAR_RE.finditer(text):
        labels.append(m.group(0))
    for m in _QUARTER_RE.finditer(text):
        labels.append(m.group(0))
    for m in re.finditer(r"\b(first|second|third|fourth)\s+half\b", text, re.I):
        labels.append(m.group(0).lower())
    return labels


def analyze_question(question: str) -> Query:
    """Classify a question: what it asks for, and which operation it needs."""
    raw = question or ""
    norm = _norm(raw)
    tokens = [t for t in norm.split() if t not in ENGINE_STOPWORDS and len(t) > 1]
    q = Query(raw=raw, norm=norm)
    q.content_raw = tokens
    q.content = {_root(t) for t in tokens}
    q.anchors = [m.group(0) for m in _NUM_RE.finditer(raw)]

    # -- intent ------------------------------------------------------------
    if re.search(r"\b(which|what)\s+(document|file|doc|docs|report|spreadsheet|presentation)s?\b", raw, re.I) \
            or re.search(r"\bwhere\b.*\b(found|mentioned|documented|stated|recorded)\b", raw, re.I):
        q.intent = "document"
    elif re.search(r"percent(age)?\s*(change|increase|decrease|difference)?\b", raw, re.I) \
            and re.search(r"\b(change|increase|decrease|growth|drop|rose|fell)\b", raw, re.I):
        q.intent = "calculation"
        q.calc_kind = "percent_change"
    elif re.search(r"\bdifference between\b", raw, re.I) \
            or re.search(r"\bhow (much|many)\s+(more|less|greater|fewer)\b", raw, re.I):
        q.intent = "calculation"
        q.calc_kind = "difference"
    elif re.search(r"\b(sum of|total of|combined (total|figure)|altogether|add(?:ed)? up)\b", raw, re.I):
        q.intent = "calculation"
        q.calc_kind = "sum"
    elif re.search(r"\bwhich is (more|less|larger|smaller|higher|greater|bigger)\b", raw, re.I) \
            or re.search(r"\bcompare\b|\bvs\.?\b", raw, re.I):
        q.intent = "comparison"
    elif re.search(r"\b(list all|name all|what are the|which of the|enumerate)\b", raw, re.I):
        q.intent = "list"

    # -- expected answer type ---------------------------------------------
    if re.search(r"^\s*when\b", raw, re.I) \
            or re.search(r"\b(what|which) (date|day|month|year|quarter)\b", raw, re.I):
        q.wants = "date"
    elif re.match(r"^\s*(who|whose|whom)\b", raw, re.I):
        # "who" is a stopword, so it never reaches q.content; the question
        # word itself is the type signal.
        q.wants = "person"
    elif "much" in norm.split() or (q.content & MONEY_CONCEPTS):
        q.wants = "money"
    elif "many" in norm.split() or (q.content & COUNT_CONCEPTS):
        q.wants = "count"
    elif q.content & DATE_CONCEPTS:
        q.wants = "date"
    elif q.content & PERSON_CONCEPTS:
        q.wants = "person"
    elif q.content & IDENTIFIER_CONCEPTS:
        q.wants = "identifier"
    elif q.content & MONEY_CONCEPTS:
        q.wants = "money"

    # -- labels for calculations and comparisons ---------------------------
    if q.intent in ("calculation", "comparison"):
        q.labels = _question_labels(raw, q)
        label_roots = {_root(w) for lab in q.labels for w in _norm(lab).split()}
        q.subject = [
            t for t in q.content_raw
            if _root(t) not in CALC_WORDS and _root(t) not in label_roots
        ]
    else:
        q.subject = list(q.content_raw)
    return q


def _question_labels(raw: str, q: Query) -> list[str]:
    """Ordered labels a calculation or comparison is about."""
    if q.intent == "comparison":
        entities = _entity_phrases(raw)
        if len(entities) >= 2:
            return entities[:2]
        parts = re.split(r"\bor\b", raw)
        parts = [p for p in parts if p.strip()]
        if len(parts) >= 2:
            return [_label_of(parts[0]), _label_of(parts[1])]
    periods = _period_labels(raw)
    if len(periods) >= 2:
        return periods[:2]
    entities = _entity_phrases(raw)
    if len(entities) >= 2:
        return entities[:2]
    m = re.search(r"\b(?:between|from)\s+(.+?)\s+(?:and|to)\s+(.+)$", raw, re.I)
    if m:
        return [_label_of(m.group(1)), _label_of(m.group(2))]
    return []


def _label_of(part: str) -> str:
    """The most specific label inside a fragment of the question."""
    entities = _entity_phrases(part)
    if entities:
        return entities[-1]
    numbers = [m.group(0) for m in _NUM_RE.finditer(part)]
    if numbers:
        return numbers[-1]
    words = [w for w in _norm(part).split() if w not in ENGINE_STOPWORDS and len(w) > 2]
    return words[-1] if words else part.strip()


# ------------------------------------------------------------------ evidence

@dataclass
class Evidence:
    text: str
    src_index: int
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int | None
    section: str
    similarity: float
    unit_index: int = 0  # position of this sentence inside its chunk
    terms: set[str] = field(default_factory=set)
    score: float = 0.0
    money: bool = False
    numbers: list[tuple[float, str, str]] = field(default_factory=list)  # value, unit, raw
    has_date: bool = False
    has_person: bool = False
    has_identifier: bool = False
    is_heading: bool = False
    label_values: dict[str, tuple[float, str, str]] = field(default_factory=dict)


def _parse_number_at(text: str, m: re.Match) -> tuple[float, str, str]:
    """Return (value, unit, raw) for the number matched at ``m``.

    ``unit`` is the currency or the quantity the number measures, so units
    and currencies can be preserved and compared. ``raw`` is the number as
    it is written in the source, so an answer can quote it unchanged.
    """
    raw_num = m.group("num")
    value = float(raw_num.replace(",", ""))
    before = text[max(0, m.start() - 4):m.start()]
    symbol = ""
    currency = ""
    for sym, code in CURRENCY_SYMBOLS.items():
        if sym in before:
            symbol, currency = sym, code
            break
    after = text[m.end():m.end() + 32]
    scale = ""
    words: list[str] = []
    rest = after
    for _ in range(3):
        wm = re.match(r"\s*([A-Za-z]+)\b", rest)
        if not wm:
            break
        word = wm.group(1)
        if word.lower() in _UNIT_STOPWORDS:
            break
        if not words and word.lower() in SCALE_WORDS and word.lower() not in CURRENCY_WORDS:
            scale = word
            value *= SCALE_WORDS[word.lower()]
        else:
            words.append(word)
        rest = rest[wm.end():]
    unit = ""
    for word in words:
        if word.lower() in CURRENCY_WORDS:
            unit = word.lower()
            break
    if not unit and words:
        unit = words[0].lower()
    if not unit:
        unit = currency
    raw = raw_num
    if scale:
        raw = f"{raw} {scale}"
    if words:
        raw = f"{raw} {words[0]}"
    if symbol and not words:
        raw = f"{symbol}{raw}"
    return value, unit, raw


def _extract_numbers(text: str) -> list[tuple[float, str, str]]:
    out: list[tuple[float, str, str]] = []
    for m in _NUM_RE.finditer(text):
        if _is_glued(text, m.start(), m.end()):
            continue  # part of an identifier or a range, not a value
        out.append(_parse_number_at(text, m))
    for m in re.finditer(r"\b(" + "|".join(WORD_NUMBERS) + r")\b", text, re.I):
        out.append((float(WORD_NUMBERS[m.group(1).lower()]), "", m.group(1)))
    return out


def _has_date(text: str) -> bool:
    if _YEAR_RE.search(text):
        return True
    if re.search(
        r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\b",
        text, re.I,
    ):
        return True
    if re.search(r"\b\d{1,2}\s*(am|pm)\b|\b\d{1,2}:\d{2}\b", text, re.I):
        return True
    return bool(re.search(r"\b\d+\s*(day|days|week|weeks|month|months|year|years|hour|hours|minute|minutes)\b", text, re.I))


def _term_weights(evidences: list[Evidence], q: Query) -> dict[str, float]:
    """Inverse-document-frequency weight per query term.

    "Atlas" and "programme" appear in most sentences of a corpus about those
    projects, so matching them alone is weak evidence. A rare term such as
    "equipment" or "offset" carries the real signal. Weights are measured on
    the retrieved evidence set, so they adapt per question.
    """
    n = max(len(evidences), 1)
    return {
        term: math.log((n + 1) / (sum(1 for ev in evidences if term in ev.terms) + 1)) + 1.0
        for term in q.content
    }


def _weighted_coverage(terms: set[str], q: Query, weights: dict[str, float]) -> float:
    total = sum(weights.values()) or 1.0
    return sum(weights[t] for t in q.content if t in terms) / total


def _build_evidence(passages: list, question: str, q: Query) -> tuple[list[Evidence], dict[str, float]]:
    """Sentence-level evidence, scored and annotated, plus query term weights."""
    evidences: list[Evidence] = []
    for p in passages:
        units = split_sentences(p.text)
        # Section metadata (the document's top-level heading) is genuine
        # context for every sentence on the page. It is attached to the term
        # set used for matching, never to the quoted answer text.
        section_terms = _content_terms(p.section)
        heading_terms: set[str] = set()
        for idx, unit in enumerate(units):
            if not unit.strip():
                continue
            ev = Evidence(
                text=unit.strip()[:MAX_SENTENCE_CHARS],
                src_index=p.src_index,
                chunk_id=p.chunk_id,
                document_id=p.document_id,
                document_name=p.document_name,
                page_number=p.page_number,
                section=p.section,
                similarity=float(p.similarity or 0.0),
                unit_index=idx,
            )
            ev.terms = _content_terms(unit) | section_terms
            if _HEADING_RE.match(unit):
                ev.is_heading = True
                heading_terms = _content_terms(unit)
            elif _TABLE_ROW_RE.search(unit) or _LIST_ITEM_RE.match(unit):
                # A table row or list item is read under its heading. Without
                # that context "| Equipment | £310,000 |" has no subject at
                # all and can never match a question about the budget.
                ev.terms = ev.terms | heading_terms
            ev.money = _money_in(unit)
            ev.numbers = _extract_numbers(unit)
            ev.has_date = _has_date(unit)
            ev.has_person = bool(_PERSON_RE.search(unit))
            ev.has_identifier = bool(_IDENTIFIER_RE.search(unit))
            evidences.append(ev)

    weights = _term_weights(evidences, q)
    for ev in evidences:
        ev.score = _score_evidence(ev, q, weights)
    return evidences, weights


def _type_signal(ev: Evidence, q: Query) -> float:
    """+1 when the sentence carries the expected answer type, -1 when the
    expected type is money and is clearly absent, 0 otherwise."""
    if q.wants == "money":
        return 1.0 if ev.money else -1.0
    if q.wants == "count":
        return 1.0 if any(v and not _looks_like_year(u) for v, _u, u in ev.numbers) else 0.0
    if q.wants == "number":
        return 1.0 if ev.numbers else 0.0
    if q.wants == "date":
        return 1.0 if ev.has_date else 0.0
    if q.wants == "person":
        return 1.0 if ev.has_person else 0.0
    if q.wants == "identifier":
        return 1.0 if ev.has_identifier else 0.0
    return 0.0


def _looks_like_year(unit: str) -> bool:
    return bool(_YEAR_RE.fullmatch(unit.strip()))


def _score_evidence(ev: Evidence, q: Query, weights: dict[str, float]) -> float:
    if not q.content:
        return 0.0
    coverage = _weighted_coverage(ev.terms, q, weights)
    anchors = 0
    for a in q.anchors:
        if a in ev.text:
            anchors += 1
    anchor_ratio = (anchors / len(q.anchors)) if q.anchors else 0.0
    score = 0.55 * coverage + 0.10 * min(max(ev.similarity, 0.0), 1.0)
    score += 0.15 * _type_signal(ev, q) + 0.10 * anchor_ratio
    if _LIST_ITEM_RE.match(ev.text) or _HEADING_RE.match(ev.text):
        score -= 0.05
    return score


def _dedupe(evidences: list[Evidence]) -> list[Evidence]:
    """Drop repeated evidence, keeping the strongest reference to it."""
    kept: list[Evidence] = []
    seen: dict[str, Evidence] = {}
    for ev in evidences:
        key = _norm(ev.text)[:160]
        prev = seen.get(key)
        if prev is None:
            seen[key] = ev
            kept.append(ev)
        elif ev.score > prev.score:
            kept[kept.index(prev)] = ev
            seen[key] = ev
    return kept


def _needs_context(text: str) -> bool:
    """A fragment that cannot be read on its own.

    Only structurally incomplete text qualifies. A short but complete
    sentence ("The safe rule is 12.") is a valid answer, and treating it as
    incomplete would pull unrelated — even hostile — neighbouring text into
    the answer.
    """
    stripped = text.strip()
    if not stripped:
        return True
    if stripped.endswith((":", ",", ";")):
        return True
    return bool(re.match(r"^(and|but|which|that|who|because|so|then)\b", stripped, re.I))


def _select_evidence(evidences: list[Evidence], q: Query, weights: dict[str, float]) -> list[Evidence]:
    """Pick the evidence that supports an answer.

    Headings are never answers: "## Data steward skills" names a topic but
    makes no claim. The best sentence is always taken; further sentences are
    added only when they contribute a meaningful share of new question weight,
    which keeps multi-fact answers complete without padding the answer with
    unrelated passages.
    """
    ranked = sorted((e for e in evidences if not e.is_heading), key=lambda e: -e.score)
    if not ranked:
        return []
    best = ranked[0]
    if best.score <= 0:
        return []
    selected = [best]
    covered = set(best.terms & q.content)
    if _needs_context(best.text):
        # A lead-in ending in ':' takes the sentence that follows it; any
        # other fragment ("... which was approved in 2019") takes the one
        # before it, so the answer reads as a complete thought.
        prev = _adjacent(best, evidences, -1)
        nxt = _adjacent(best, evidences, +1)
        if best.text.rstrip().endswith(":"):
            ctx = nxt or prev
        else:
            ctx = prev or nxt
        if ctx is not None and _INSTRUCTION_RE.search(ctx.text):
            ctx = None  # never quote instruction-shaped text as context
        if ctx is None:
            # A structurally incomplete fragment with no usable neighbour is
            # not an answer ("The badge code is:"). Refuse instead.
            return []
        selected = [best, ctx] if best.text.rstrip().endswith(":") else [ctx, best]
        covered |= ctx.terms & q.content
    # The best-scoring sentence can be topically right yet never answer the
    # type the question asks for ("The Atlas Programme uses three satellite
    # relays." when the question is who operates them). When the adjacent
    # sentence inside the same chunk carries the expected answer type and
    # shares a content term with the question, include it too. Unrelated —
    # including hostile — neighbours fail both conditions.
    if _type_signal(best, q) <= 0 and q.content and best.score > 0:
        best_coverage = _weighted_coverage(best.terms, q, weights)
        if best_coverage >= COVERAGE_GATE:
            for step in (1, -1):
                cand = _adjacent(best, evidences, step)
                if cand is None or cand in selected:
                    continue
                if _type_signal(cand, q) <= 0:
                    continue
                if not (cand.terms & q.content):
                    continue
                if _INSTRUCTION_RE.search(cand.text):
                    continue
                selected.append(cand)
                covered |= cand.terms & q.content
                break
    for ev in ranked[1:]:
        if len(selected) >= MAX_EVIDENCE:
            break
        if ev in selected:
            continue
        if ev.score < 0.6 * best.score:
            break
        if _INSTRUCTION_RE.search(ev.text):
            continue
        new_terms = (ev.terms & q.content) - covered
        if not new_terms:
            continue
        new_mass = sum(weights.get(t, 0.0) for t in new_terms)
        if new_mass < PAD_MIN_SHARE * (sum(weights.values()) or 1.0):
            continue
        selected.append(ev)
        covered |= new_terms
    return selected


def _adjacent(ev: Evidence, evidences: list[Evidence], step: int) -> Evidence | None:
    """The sentence next to ``ev`` inside the same chunk, if it exists."""
    target = ev.unit_index + step
    for other in evidences:
        if (other.chunk_id == ev.chunk_id and other.unit_index == target
                and other.text != ev.text):
            return other
    return None


def _coverage(selected: list[Evidence], q: Query, weights: dict[str, float]) -> float:
    if not q.content:
        return 0.0
    covered: set[str] = set()
    for ev in selected:
        covered |= ev.terms & q.content
    total = sum(weights.values()) or 1.0
    return sum(weights.get(t, 0.0) for t in covered) / total


# ------------------------------------------------------------------ numbers

def _label_value(ev: Evidence, label: str, wants: str = "") -> tuple[float, str, str] | None:
    """The number in ``ev`` that belongs to ``label``.

    Candidates are ranked by whether they can be the answer the question asks
    for (a currency value for a money question, a non-year value otherwise)
    and then by distance to the label. A bare year next to the label is period
    metadata, not the value: in "the budget for 2024 is £3,560,000" the value
    is the amount. Returns None when the sentence is ambiguous about which
    number belongs to the label (for example "rose from 100 to 150 in 2024").
    """
    label_norm = _norm(label)
    if not label_norm:
        return None
    text_norm = _norm(ev.text)
    pos = text_norm.find(label_norm)
    if pos < 0:
        return None
    if _FROM_TO_RE.search(ev.text) and len(ev.numbers) > 1:
        return None  # ambiguous ordering
    candidates: list[tuple[int, float, str, str]] = []
    for m in _NUM_RE.finditer(ev.text):
        if _norm(m.group("num")) == label_norm:
            continue  # the label's own number is not its value
        if _is_glued(ev.text, m.start(), m.end()):
            continue  # "AUR-2024-0917" is a code, not a value for "2024"
        value, unit, raw = _parse_number_at(ev.text, m)
        candidates.append((m.start(), value, unit, raw))
    if not candidates:
        # Word numbers ("three satellite relays") have no regex match but are
        # still values. They carry the same 4-tuple shape so every later
        # branch can treat candidates uniformly.
        for value, unit, raw in ev.numbers:
            if _norm(raw) == label_norm:
                continue
            start = ev.text.find(raw)
            if start < 0:
                continue
            candidates.append((start, value, unit, raw))
    if not candidates:
        return None

    def rank(c: tuple[int, float, str, str]) -> tuple[int, int]:
        return (0 if _value_matches_wants(c[1], c[2], c[3], wants) else 1, abs(c[0] - pos))

    ranked = sorted(candidates, key=rank)
    best = rank(ranked[0])
    if len(ranked) > 1:
        second = rank(ranked[1])
        if best[0] == second[0] and abs(best[1] - second[1]) <= 2:
            return None  # two equally plausible values
    _start, value, unit, raw = ranked[0]
    return value, unit, raw


def _is_currency_unit(unit: str) -> bool:
    u = (unit or "").lower()
    return bool(u) and (u in CURRENCY_WORDS or u in {c.lower() for c in CURRENCY_SYMBOLS.values()})


def _value_matches_wants(value: float, unit: str, raw: str, wants: str) -> bool:
    """Whether a number can be the answer type the question asks for."""
    if wants == "money":
        return _is_currency_unit(unit)
    if wants in ("count", "number", ""):
        return not _looks_like_year(raw)
    return True


def _preferred_values(values: list[tuple], wants: str = "", q: Query | None = None,
                      periods: set[str] | None = None) -> list[tuple]:
    """Keep and rank the values that answer *this* question.

    A money calculation must not mix a currency amount with a bare count from
    an unrelated sentence ("Phase 3 began ... in January 2024"). A question
    that names a reporting period must not resolve to another period's value,
    and when several sentences mention the label the one covering more of the
    rest of the question wins (the *total* budget, not the *core research*
    budget).
    """
    out = list(values)
    if not out:
        return out
    if wants == "money":
        money = [v for v in out if _is_currency_unit(v[1])]
        if money:
            out = money
    if periods:
        window = [v for v in out if not _period_tokens(v[3].text) or (_period_tokens(v[3].text) & periods)]
        if window:
            out = window
    if q is not None:
        out = sorted(out, key=lambda v: -len(v[3].terms & q.content))
    return out


def _label_values(evidences: list[Evidence], label: str, wants: str = "") -> list[tuple[float, str, str, Evidence]]:
    out = []
    for ev in evidences:
        if ev.is_heading:
            continue  # a heading names a topic; it never states a value
        got = _label_value(ev, label, wants)
        if got is not None:
            out.append((got[0], got[1], got[2], ev))
    return out


def _units_compatible(a: str, b: str) -> bool:
    if not a or not b:
        return True
    return a.lower() == b.lower()


# --------------------------------------------------------------- answer text

def _render(evidence: list[Evidence]) -> str:
    return " ".join(f"{ev.text} [src:{ev.src_index}]" for ev in evidence)


def _refusal(reason: str) -> "DeterministicAnswer":
    return DeterministicAnswer(
        answer="ANSWER_INSUFFICIENT_EVIDENCE: " + reason,
        sufficient=False,
        src_indexes=[],
        mode="insufficient",
        reason=reason,
    )


@dataclass
class DeterministicAnswer:
    answer: str
    sufficient: bool
    src_indexes: list[int] = field(default_factory=list)
    mode: str = "factual"
    reason: str = ""


# -------------------------------------------------------------------- engine

def generate_deterministic_answer(
    passages: list["Passage"],
    question: str,
    history: list[dict] | None = None,
) -> DeterministicAnswer:
    """Answer ``question`` from ``passages`` without calling a model.

    ``history`` is accepted for interface symmetry with the AI path and is
    deliberately ignored: conversation history is background, never evidence.
    """
    del history
    if not passages:
        return _refusal("No passages were retrieved for this question.")

    q = analyze_question(question)
    if not q.content:
        return _refusal("The question does not contain a term that can be matched against the documents.")

    evidences, weights = _build_evidence(passages, question, q)
    if not evidences:
        return _refusal("The retrieved passages contain no readable text.")

    if q.intent == "calculation":
        return _answer_calculation(evidences, q)
    if q.intent == "comparison":
        return _answer_comparison(evidences, q)

    selected = _select_evidence(evidences, q, weights)
    coverage = _coverage(selected, q, weights)
    if not selected or coverage < COVERAGE_GATE:
        return _refusal(
            f"The retrieved passages do not contain enough information to answer "
            f"\"{question.strip()}\"."
        )

    selected = _dedupe(selected)
    # Conflict: two different documents state different values for the same
    # subject. Report both instead of silently picking one. The check runs
    # over every close-scoring candidate, not only the selected evidence,
    # because a conflicting sentence adds no new content term and would
    # otherwise never be selected.
    conflict = _detect_conflict(_close_candidates(evidences, q), q)

    if q.intent == "document":
        # A document question may be answered by more than one file. When two
        # documents disagree about the value, both are reported: naming only
        # one of them would hide the disagreement.
        docs_ev = list(selected)
        if conflict:
            for ev in conflict:
                if ev not in docs_ev:
                    docs_ev.append(ev)
        names = []
        for ev in docs_ev:
            if ev.document_name not in names:
                names.append(ev.document_name)
        where = ", ".join(names)
        label = "document" if len(names) == 1 else "documents"
        text = " — source: ".join(f"{ev.text} [src:{ev.src_index}]" for ev in docs_ev)
        return DeterministicAnswer(
            answer=f"{text} ({label}: {where})",
            sufficient=True,
            src_indexes=[ev.src_index for ev in docs_ev],
            mode="document",
        )

    if q.intent == "list" and len(selected) > 1:
        return DeterministicAnswer(
            answer=_render(selected),
            sufficient=True,
            src_indexes=[ev.src_index for ev in selected],
            mode="list",
        )

    # Conflict: two different documents state different values for the same
    # subject. Report both instead of silently picking one.
    if conflict:
        a, b = conflict
        return DeterministicAnswer(
            answer=(
                "The retrieved documents report conflicting values for this. "
                f"{a.text} [src:{a.src_index}] {b.text} [src:{b.src_index}]"
            ),
            sufficient=True,
            src_indexes=[a.src_index, b.src_index],
            mode="conflict",
        )

    text = _render(selected)
    if len(text) > MAX_ANSWER_CHARS:
        text = text[:MAX_ANSWER_CHARS].rsplit(" ", 1)[0]
    mode = "multi_document" if len({ev.document_id for ev in selected}) > 1 else "factual"
    return DeterministicAnswer(
        answer=text,
        sufficient=True,
        src_indexes=[ev.src_index for ev in selected],
        mode=mode,
    )


def _close_candidates(evidences: list[Evidence], q: Query) -> list[Evidence]:
    """Sentences that score close to the best one for this question."""
    ranked = [ev for ev in evidences if not ev.is_heading]
    if not ranked:
        return []
    best = max(ev.score for ev in ranked)
    if best <= 0:
        return []
    return [ev for ev in ranked if ev.score >= 0.7 * best]


def _period_tokens(text: str) -> set[str]:
    """Years and quarters mentioned in a sentence."""
    return set(_YEAR_RE.findall(text)) | {m.group(0).lower() for m in _QUARTER_RE.finditer(text)}


def _same_subject(a: Evidence, b: Evidence, q: Query) -> bool:
    """Whether two sentences are about the same thing, not merely the same file.

    They must match the same query terms, refer to compatible reporting
    periods, and carry the same kind of value (two money amounts, two counts).
    Otherwise "three satellite relays" and "a £2,150,000 budget" would look
    like a disagreement about one number.
    """
    terms_a = a.terms & q.content
    terms_b = b.terms & q.content
    if not terms_a or terms_a != terms_b:
        return False
    periods_a, periods_b = _period_tokens(a.text), _period_tokens(b.text)
    if periods_a and periods_b and not (periods_a & periods_b):
        return False
    if _money_in(a.text) != _money_in(b.text):
        return False
    if q.wants == "count" and (_money_in(a.text) or _money_in(b.text)):
        return False  # a count question is not answered by comparing amounts
    units_a = {u.lower() for _v, u, _r in a.numbers if u}
    units_b = {u.lower() for _v, u, _r in b.numbers if u}
    if units_a and units_b and not (units_a & units_b):
        return False
    return True


def _detect_conflict(candidates: list[Evidence], q: Query) -> tuple[Evidence, Evidence] | None:
    """Two documents giving different values for the same subject."""
    if q.wants not in ("money", "count", "number"):
        return None
    with_values = [ev for ev in candidates if ev.numbers]
    for i, a in enumerate(with_values):
        for b in with_values[i + 1:]:
            if a.document_id == b.document_id:
                continue
            if not _same_subject(a, b, q):
                continue  # different subjects, periods or value types
            values_a = {round(v, 6) for v, _u, _r in a.numbers}
            values_b = {round(v, 6) for v, _u, _r in b.numbers}
            if values_a & values_b:
                continue  # same value: agreement, not conflict
            return a, b
    return None


def _fmt_num(value: float) -> str:
    """Format a number without scientific notation or trailing zeros."""
    rounded = round(value, 4)
    if abs(rounded - int(rounded)) < 1e-9:
        return f"{int(rounded):,}"
    return f"{rounded:,.4f}".rstrip("0").rstrip(".")


def _fmt_scaled(value: float, operands: list[str]) -> str:
    """Format a derived total in the scale the operands were written in."""
    for raw in operands:
        low = raw.lower()
        for word, factor in SCALE_WORDS.items():
            if word in low:
                return f"{_fmt_num(value / factor)} {word}"
    return _fmt_num(value)


def _with_unit(text: str, unit: str, operands: list[str]) -> str:
    """Attach the operands' shared currency symbol (or unit code) to a total.

    The derived number is ours, so it must be presented in the unit the
    quoted inputs were written in; when the inputs use one currency symbol
    the result gets that symbol instead of a bare number or an ISO code.
    """
    symbol = next((raw[:1] for raw in operands if raw[:1] in CURRENCY_SYMBOLS), "")
    if symbol:
        return f"{symbol}{text}"
    if unit and not text.lower().endswith(unit.lower()):
        return f"{text} {unit}"
    return text


def _answer_calculation(evidences: list[Evidence], q: Query) -> DeterministicAnswer:
    if len(q.labels) < 2:
        return _refusal(
            f"The calculation needs two comparable periods or values, but the question does not name two."
        )

    label_a, label_b = q.labels[0], q.labels[1]
    periods = set(_period_labels(q.raw))
    values_a = _preferred_values(_label_values(evidences, label_a, q.wants), q.wants, q, periods)
    values_b = _preferred_values(_label_values(evidences, label_b, q.wants), q.wants, q, periods)

    missing = [lab for lab, vals in ((label_a, values_a), (label_b, values_b)) if not vals]
    if missing:
        found = []
        for lab, vals in ((label_a, values_a), (label_b, values_b)):
            if vals:
                found.append(f"{lab} ({vals[0][2]})")
        detail = f" The retrieved passages provide {', '.join(found)}." if found else ""
        return _refusal(
            f"To compute this I need a verified value for {missing[0]}, which the retrieved passages do not contain."
            + detail
        )

    conflict_a = _label_conflict(values_a, q)
    if conflict_a:
        return _conflict_answer(conflict_a[0], conflict_a[1], label_a)
    conflict_b = _label_conflict(values_b, q)
    if conflict_b:
        return _conflict_answer(conflict_b[0], conflict_b[1], label_b)

    value_a, unit_a, raw_a, ev_a = values_a[0]
    value_b, unit_b, raw_b, ev_b = values_b[0]

    if not _units_compatible(unit_a, unit_b):
        return _refusal(
            f"The values for {label_a} ({raw_a}) and {label_b} ({raw_b}) use different units, "
            "so they cannot be compared."
        )
    if value_a == value_b and q.calc_kind == "percent_change":
        return DeterministicAnswer(
            answer=(
                f"{_subject_phrase(q)} did not change between {label_a} and {label_b} "
                f"(both {raw_a}). [src:{ev_a.src_index}]"
            ),
            sufficient=True,
            src_indexes=[ev_a.src_index, ev_b.src_index],
            mode="calculation",
        )
    if q.calc_kind == "percent_change" and value_a == 0:
        return _refusal(
            f"The value for {label_a} is zero, so a percentage change cannot be computed."
        )

    subject = _subject_phrase(q)
    if q.calc_kind == "percent_change":
        pct = (value_b - value_a) / value_a * 100.0
        direction = "increased" if pct >= 0 else "decreased"
        answer = (
            f"{subject} {direction} by {_fmt_num(abs(pct))}% "
            f"(from {raw_a} in {label_a} to {raw_b} in {label_b}). "
            f"[src:{ev_a.src_index}] [src:{ev_b.src_index}]"
        )
    elif q.calc_kind == "difference":
        magnitude = abs(value_b - value_a)
        scaled = _with_unit(_fmt_scaled(magnitude, [raw_a, raw_b]), unit_a or unit_b, [raw_a, raw_b])
        answer = (
            f"The difference between {label_a} and {label_b} is {scaled} "
            f"({raw_a} versus {raw_b}). [src:{ev_a.src_index}] [src:{ev_b.src_index}]"
        )
    else:  # sum
        total = value_a + value_b
        scaled = _with_unit(_fmt_scaled(total, [raw_a, raw_b]), unit_a or unit_b, [raw_a, raw_b])
        answer = (
            f"The combined total is {scaled} "
            f"({raw_a} plus {raw_b}). [src:{ev_a.src_index}] [src:{ev_b.src_index}]"
        )
    return DeterministicAnswer(
        answer=answer,
        sufficient=True,
        src_indexes=[ev_a.src_index, ev_b.src_index],
        mode="calculation",
    )


def _label_conflict(values, q: Query):
    """Two documents giving different values for the same label.

    Returns (first, second) — each a (value, unit, raw, evidence) tuple —
    or None when the documents agree, or when they are talking about
    different quantities or periods.
    """
    if not values:
        return None
    first = values[0]
    for other in values[1:]:
        if other[3].document_id == first[3].document_id:
            continue
        if round(other[0], 6) == round(first[0], 6):
            continue  # the same value in two documents: agreement
        if not _same_subject(first[3], other[3], q):
            continue  # different subject, period or value type
        return first, other
    return None


def _conflict_answer(first, second, label: str) -> DeterministicAnswer:
    """Report two disagreeing values with their sources instead of picking one."""
    a, b = first[3], second[3]
    return DeterministicAnswer(
        answer=(
            f"The retrieved documents give conflicting values for {label}. "
            f"{a.text} [src:{a.src_index}] {b.text} [src:{b.src_index}]"
        ),
        sufficient=True,
        src_indexes=[a.src_index, b.src_index],
        mode="conflict",
    )


def _answer_comparison(evidences: list[Evidence], q: Query) -> DeterministicAnswer:
    if len(q.labels) < 2:
        return _refusal("The comparison needs two named values, but the question does not name two.")
    label_a, label_b = q.labels[0], q.labels[1]
    periods = set(_period_labels(q.raw))
    values_a = _preferred_values(_label_values(evidences, label_a, q.wants), q.wants, q, periods)
    values_b = _preferred_values(_label_values(evidences, label_b, q.wants), q.wants, q, periods)
    if not values_a or not values_b:
        missing = label_a if not values_a else label_b
        return _refusal(
            f"The retrieved passages do not contain a verified value for {missing}, "
            "so the two values cannot be compared."
        )
    conflict_a = _label_conflict(values_a, q)
    if conflict_a:
        return _conflict_answer(conflict_a[0], conflict_a[1], label_a)
    conflict_b = _label_conflict(values_b, q)
    if conflict_b:
        return _conflict_answer(conflict_b[0], conflict_b[1], label_b)

    value_a, unit_a, raw_a, ev_a = values_a[0]
    value_b, unit_b, raw_b, ev_b = values_b[0]
    if not _units_compatible(unit_a, unit_b):
        return _refusal(
            f"The values for {label_a} ({raw_a}) and {label_b} ({raw_b}) use different units, "
            "so they cannot be compared."
        )
    if value_a == value_b:
        answer = (
            f"{label_a} and {label_b} are equal ({raw_a}). "
            f"[src:{ev_a.src_index}] [src:{ev_b.src_index}]"
        )
    else:
        if value_a > value_b:
            big, big_raw, big_ev = label_a, raw_a, ev_a
            small, small_raw, small_ev = label_b, raw_b, ev_b
        else:
            big, big_raw, big_ev = label_b, raw_b, ev_b
            small, small_raw, small_ev = label_a, raw_a, ev_a
        answer = (
            f"{big} is larger: {big_raw} [src:{big_ev.src_index}] versus {small_raw} "
            f"[src:{small_ev.src_index}] for {small}."
        )
    return DeterministicAnswer(
        answer=answer,
        sufficient=True,
        src_indexes=[ev_a.src_index, ev_b.src_index],
        mode="comparison",
    )


def _subject_phrase(q: Query) -> str:
    words = [w for w in q.subject if w not in CALC_WORDS]
    if not words:
        return "The value"
    phrase = " ".join(words[:3])
    return phrase[0].upper() + phrase[1:]
