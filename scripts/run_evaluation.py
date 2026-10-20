"""Run the end-to-end evaluation against the authored dataset and write reports.

Usage: python scripts/run_evaluation.py [--out DIR]
Credentials are taken from .env; evaluation uses the currently configured
embedding/LLM providers (the deterministic mock provider for testing).
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/backend")
os.environ.setdefault("ENVIRONMENT", "test")

from pathlib import Path  # noqa: E402

from app.db.session import Base, get_engine, get_session_factory  # noqa: E402
from app.evaluation.framework import run_evaluation, write_reports  # noqa: E402
from app.models import models  # noqa: E402  (register tables)
from app.models.models import User  # noqa: E402
from app.security.security import hash_password  # noqa: E402


def main() -> None:
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else Path("reports")
    engine = get_engine()
    Base.metadata.create_all(engine)
    db = get_session_factory()()
    email = "eval-runner@documind.local"
    user = db.query(User).filter(User.email == email).one_or_none()
    if not user:
        import uuid

        user = User(id=uuid.uuid4().hex, email=email, password_hash=hash_password(os.urandom(24).hex()))
        db.add(user)
        db.commit()
    run = run_evaluation(db, user.id)
    json_path, md_path = write_reports(run, out)
    print(f"run_id={run.id}")
    print(f"metrics={run.results}")
    print(f"wrote {json_path} and {md_path}")


if __name__ == "__main__":
    main()
