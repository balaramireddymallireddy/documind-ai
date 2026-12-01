"""Run the stress evaluation in an isolated scratch environment.

Creates a temporary SQLite database and storage directory *before* importing
the application, so the development database and existing user data are never
touched. Embeddings can come from the deterministic mock provider or from a
local sentence-transformers model; the LLM stays on the deterministic mock
unless the environment already configures another one.

Usage:
    python scripts/run_rag_stress.py
    python scripts/run_rag_stress.py --provider sentence_transformers \
        --model sentence-transformers/all-MiniLM-L6-v2 --dimensions 384 \
        --json /tmp/minilm.json
    python scripts/run_rag_stress.py --provider sentence_transformers ... \
        --compare /tmp/mock.json --compare-out /tmp/comparison.md

The real model is downloaded/loaded only when explicitly requested. A missing
package or unavailable weights abort the run with an actionable error; they
never silently fall back to mock embeddings.
"""
import argparse
import json
import os
import resource
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))

DEFAULT_ST_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", choices=["mock", "sentence_transformers"], default="mock")
    parser.add_argument("--model", default=None, help="embedding model name (default depends on provider)")
    parser.add_argument("--dimensions", type=int, default=None, help="must match the model's output")
    parser.add_argument("--device", default="cpu", help="sentence-transformers device (cpu, mps, cuda)")
    parser.add_argument("--local-files-only", action="store_true", help="never download weights")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--distractors", action="store_true", help="index the unlabelled distractor corpus too")
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--json", default=None, help="write the full report to this path")
    parser.add_argument("--compare", default=None, help="baseline report to compare against")
    parser.add_argument("--compare-out", default=None, help="write the comparison markdown here")
    return parser.parse_args()


ARGS = _parse_args()

_SCRATCH = tempfile.mkdtemp(prefix="documind-stress-")
os.environ["ENVIRONMENT"] = "test"
os.environ["DATABASE_URL"] = f"sqlite:///{os.path.join(_SCRATCH, 'stress.db')}"
os.environ["STORAGE_DIR"] = os.path.join(_SCRATCH, "storage")
os.environ["JWT_SECRET"] = "scratch-stress-evaluation-secret"
os.makedirs(os.environ["STORAGE_DIR"], exist_ok=True)

# Provider configuration must happen before the application imports settings.
os.environ["EMBEDDING_PROVIDER"] = ARGS.provider
if ARGS.model:
    os.environ["EMBEDDING_MODEL"] = ARGS.model
elif ARGS.provider == "sentence_transformers":
    os.environ["EMBEDDING_MODEL"] = DEFAULT_ST_MODEL
if ARGS.dimensions:
    os.environ["EMBEDDING_DIMENSIONS"] = str(ARGS.dimensions)
elif ARGS.provider == "sentence_transformers":
    os.environ["EMBEDDING_DIMENSIONS"] = "384"
os.environ["EMBEDDING_DEVICE"] = ARGS.device
os.environ["EMBEDDING_BATCH_SIZE"] = str(ARGS.batch_size)
os.environ["EMBEDDING_LOCAL_FILES_ONLY"] = "true" if ARGS.local_files_only else "false"

from app.core.config import get_settings  # noqa: E402
from app.db.session import Base, get_engine, get_session_factory  # noqa: E402
from app.evaluation.stress import evaluate  # noqa: E402
from app.models.models import User  # noqa: E402
from app.rag.providers import ProviderError, preload_embedding_model  # noqa: E402
from app.security.security import hash_password  # noqa: E402


def _peak_rss_mb() -> float:
    """Peak RSS of this process (macOS reports bytes, Linux kilobytes)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1024 * 1024), 1) if sys.platform == "darwin" else round(peak / 1024, 1)


def main() -> int:
    engine = get_engine()
    Base.metadata.create_all(engine)
    db = get_session_factory()()
    try:
        import uuid

        email = "stress-runner@documind.local"
        user = db.query(User).filter(User.email == email).one_or_none()
        if not user:
            user = User(id=uuid.uuid4().hex, email=email, password_hash=hash_password(os.urandom(24).hex()))
            db.add(user)
            db.commit()

        settings = get_settings()
        resources = {"provider": settings.embedding_provider, "model": settings.embedding_model,
                     "dimensions": settings.embedding_dimensions, "device": ARGS.device}
        try:
            preload = preload_embedding_model()
        except ProviderError as exc:
            print(f"embedding provider unavailable: {exc}", file=sys.stderr)
            return 2
        resources.update(
            model_load_ms=preload["load_ms"],
            configured_dimensions=preload["dimensions"],
            peak_rss_mb=_peak_rss_mb(),
            weights_loaded=settings.embedding_provider == "sentence_transformers",
        )

        report = evaluate(
            db, user.id, top_k=ARGS.top_k or None, distractors=ARGS.distractors
        )
        report["resources"] = resources
        summary = {k: v for k, v in report.items() if k != "cases"}
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        failures = [c for c in report["cases"] if not c["behaviour_ok"]]
        print(f"\ncase failures: {len(failures)}/{report['cases_total']}")
        for c in failures:
            print(f"- {c['id']}: expected sufficient={c['expected_sufficient']} got={c['evidence_sufficient']}")
            print(f"    Q: {c['question']}")
            print(f"    A: {c['answer'][:240]}")
        if ARGS.json:
            with open(ARGS.json, "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=2, ensure_ascii=False)
            print(f"\nwrote {ARGS.json}")
        print(f"scratch dir: {_SCRATCH}")

        if ARGS.compare:
            from app.evaluation.compare import compare_reports, render_markdown

            with open(ARGS.compare, encoding="utf-8") as fh:
                baseline = json.load(fh)
            result = compare_reports(baseline, report)
            markdown = render_markdown(result)
            print("\n" + markdown)
            if ARGS.compare_out:
                with open(ARGS.compare_out, "w", encoding="utf-8") as fh:
                    fh.write(markdown)
                    fh.write("\n```json\n")
                    fh.write(json.dumps(result["summary"], indent=2))
                    fh.write("\n```\n")
                print(f"wrote {ARGS.compare_out}")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
