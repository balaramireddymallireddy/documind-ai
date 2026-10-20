"""Text extraction for supported formats: PDF, TXT, Markdown, DOCX.

Extraction failures raise IngestionError with a safe, non-sensitive message.
"""
import hashlib
import io
import re

from pypdf import PdfReader
from docx import Document as DocxDocument


class IngestionError(Exception):
    pass


def _clean(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[\u2028\u2029]", "\n", text)
    # collapse repeated whitespace on lines but keep paragraphs
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_pdf(data: bytes) -> list[dict]:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            # encrypted PDFs we cannot read: refuse clearly
            try:
                reader.decrypt("")
            except Exception:
                raise IngestionError("The PDF is password-protected and cannot be processed.")
        pages = []
        for i, page in enumerate(reader.pages, start=1):
            text = _clean(page.extract_text() or "")
            pages.append({"text": text, "page_number": i, "section": ""})
        if not pages or all(not p["text"] for p in pages):
            raise IngestionError("No selectable text found in the PDF (scanned image PDFs are not supported).")
        return pages
    except IngestionError:
        raise
    except Exception:
        raise IngestionError("The PDF could not be parsed (corrupt or unsupported structure).")


def parse_txt(data: bytes) -> list[dict]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise IngestionError("Invalid text document: file is not UTF-8 text.")
    return [{"text": _clean(text), "page_number": None, "section": ""}]


def parse_markdown(data: bytes) -> list[dict]:
    text = _clean(data.decode("utf-8", errors="strict")) if _is_utf8(data) else None
    if text is None:
        raise IngestionError("Invalid Markdown: file is not UTF-8 text.")
    pages = [{"text": text, "page_number": None, "section": ""}]
    # split Markdown into pages by top-level headings, recorded as sections
    parts = re.split(r"\n(?=# )", "\n" + text)
    pages = []
    # Header structure is preserved as plain text; headings act as sections.
    for part in (p.strip() for p in parts):
        if not part:
            continue
        m = re.match(r"#\s+([^\n]+)", part)
        section = (m.group(1)[:200] if m else "")
        pages.append({"text": part, "page_number": None, "section": section})
    return pages or [{"text": text, "page_number": None, "section": ""}]


def _is_utf8(data: bytes) -> bool:
    try:
        data.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def parse_docx(data: bytes) -> list[dict]:
    try:
        doc = DocxDocument(io.BytesIO(data))
    except Exception:
        raise IngestionError("The DOCX could not be parsed (corrupt or unsupported file).")
    blocks = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style = (para.style.name or "").lower() if para.style is not None else ""
        if style.startswith("heading"):
            blocks.append({"heading": text, "text": f"\n## {text}", "page_number": 1, "section": text})
        else:
            blocks.append({"heading": "", "text": text, "page_number": 1, "section": ""})
    if not blocks:
        raise IngestionError("The DOCX document contains no readable text.")
    # Group DOCX paragraphs into pseudo-pages of ~3500 chars with section context
    pages, cur_text, current_section = [], "", ""
    for b in blocks:
        if b["heading"]:
            if cur_text:
                pages.append({"text": _clean(cur_text), "page_number": len(pages) + 1, "section": current_section})
                cur_text = ""
            current_section = b["heading"][:200]
        cur_text += "\n" + b["text"]
        if len(cur_text) > 3500:
            pages.append({"text": _clean(cur_text), "page_number": len(pages) + 1, "section": current_section})
            cur_text = ""
    if cur_text.strip():
        pages.append({"text": _clean(cur_text), "page_number": len(pages) + 1, "section": current_section})
    return pages


PARSERS = {
    "pdf": parse_pdf,
    "txt": parse_txt,
    "md": parse_markdown,
    "docx": parse_docx,
}


def detect_type(filename: str, declared_type: str, data: bytes) -> str:
    """Validate real content, not just declared MIME type."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext == "pdf" or data[:5] == b"%PDF-":
        return "pdf"
    if data[:2] == b"PK" and data[4:5] == b"\x03" and (ext == "docx" or "wordprocessingml" in declared_type):
        return "docx"
    if ext in ("txt", "md", "markdown"):
        return "md" if ext in ("md", "markdown") else "txt"
    if _is_utf8(data) and (ext in ("txt", "md", "markdown") or not ext):
        return "md" if ("markdown" in declared_type or ext == "md") else "txt"
    return ext if ext in PARSERS else "unknown"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
