"""Operator CLI for migrating a corpus into a new embedding vector space.

The tool is **read-only by default**: without ``--apply`` it only reports what
would happen. Re-indexing is never started automatically, by the application
or by this script; an operator has to approve it explicitly and has to name
the target vector space, so a changed environment (a different model, a
different width, a different endpoint) can never be re-indexed by accident.

Usage:
    # 1. What would change? (read-only, touches nothing)
    python scripts/reindex_embeddings.py

    # 2. Preflight: the provider must be able to produce vectors
    python scripts/reindex_embeddings.py --check-provider

    # 3. Migrate, in batches, with the signature acknowledged explicitly
    python scripts/reindex_embeddings.py --apply --signature <signature>
    python scripts/reindex_embeddings.py --apply --signature <signature> \
        --batch-size 10 --owner alice@example.com

Guarantees:
* Document ids, owners, files, metadata, conversations and permissions are
  never changed - only the stored vectors and the index bookkeeping.
* A document that fails keeps its previous index (the swap is one transaction).
* A broken provider aborts the run; the mock embedder is never substituted for
  a real provider.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))

from app.db.session import get_session_factory  # noqa: E402
from app.ingestion.reindex import (  # noqa: E402
    ACTION_REINDEX,
    plan_reindex,
    reindex_documents,
)
from app.models.models import User  # noqa: E402
from app.rag.providers import check_embedding_provider_ready, embedding_signature  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="perform the re-index (default: dry run, nothing is written)",
    )
    parser.add_argument(
        "--signature",
        default=None,
        help="the target vector-space signature to acknowledge (required with --apply)",
    )
    parser.add_argument("--batch-size", type=int, default=5, help="documents per batch")
    parser.add_argument("--owner", default=None, help="limit to one owner (email or id)")
    parser.add_argument(
        "--document", action="append", default=None, help="limit to these document ids (repeatable)"
    )
    parser.add_argument(
        "--include-current",
        action="store_true",
        help="also re-embed documents that already use the active vector space",
    )
    parser.add_argument("--limit", type=int, default=0, help="stop after N documents")
    parser.add_argument("--check-provider", action="store_true", help="only check the provider")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    return parser.parse_args()


def _resolve_owner(db, value: str | None) -> str | None:
    if not value:
        return None
    user = db.query(User).filter(User.id == value).one_or_none()
    if user is None:
        user = db.query(User).filter(User.email == value.strip().lower()).one_or_none()
    if user is None:
        print(f"no such owner: {value}", file=sys.stderr)
        raise SystemExit(2)
    return user.id


def _print_plan(plan, as_json: bool) -> None:
    if as_json:
        print(json.dumps(plan.to_dict(), indent=2, ensure_ascii=False))
        return
    print("Embedding re-index plan (dry run - nothing was written)")
    print(f"  target signature : {plan.signature}")
    print(f"  provider / model : {plan.provider} / {plan.model} ({plan.dimensions}d)")
    print(f"  documents        : {plan.total_documents} total")
    print(f"    current        : {plan.current_documents}")
    print(f"    stale          : {plan.stale_documents} (different vector space)")
    print(f"    pending        : {plan.pending_documents}")
    print(f"    missing        : {plan.missing_documents} (indexed without vectors)")
    print(f"    failed         : {plan.failed_documents}")
    print(f"  would re-index   : {plan.affected}")
    print(f"  blocked          : {plan.blocked}")
    print(f"  need reprocess   : {plan.reprocess}")
    for candidate in plan.candidates:
        if candidate.action == ACTION_REINDEX or candidate.blocked:
            suffix = f"  [{candidate.blocked}]" if candidate.blocked else ""
            print(
                f"    - {candidate.document_id}  {candidate.filename}  "
                f"{candidate.state}  {candidate.stored_signature_label}"
                f"{suffix}"
            )


def main() -> int:
    args = _parse_args()
    db = get_session_factory()()

    try:
        active_signature = embedding_signature()
        if args.check_provider:
            status = check_embedding_provider_ready()
            print(json.dumps(status, indent=2, ensure_ascii=False))
            return 0 if status.get("ok") else 2

        # The provider must be able to produce vectors before anything is
        # touched. A real provider that fails is never replaced by the mock.
        provider_status = check_embedding_provider_ready()
        if not provider_status.get("ok"):
            print(
                f"embedding provider is not usable: {provider_status.get('detail')}",
                file=sys.stderr,
            )
            return 2

        owner_id = _resolve_owner(db, args.owner)
        plan = plan_reindex(
            db,
            owner_id=owner_id,
            document_ids=args.document,
            include_current=args.include_current,
        )
        _print_plan(plan, args.json)

        if not args.apply:
            print("\nDry run only. Re-run with --apply --signature <signature> to migrate.")
            return 0

        if not args.signature:
            print(
                "--apply requires --signature: copy the target signature from the plan "
                "above so the operator states which vector space is written.",
                file=sys.stderr,
            )
            return 2
        if args.signature != active_signature:
            print(
                f"signature mismatch: --signature {args.signature!r} is not the active "
                f"signature {active_signature!r}. Nothing was changed.",
                file=sys.stderr,
            )
            return 2

        targets = [
            c.document_id
            for c in plan.candidates
            if c.needs_reindex and c.action == ACTION_REINDEX and not c.blocked
        ]
        if args.limit and args.limit > 0:
            targets = targets[: args.limit]
        if not targets:
            print("\nNothing to re-index.")
            return 0

        print(f"\nRe-indexing {len(targets)} document(s) with {active_signature} "
              f"(batch size {args.batch_size})")

        def progress(outcome: dict) -> None:
            if outcome["status"] == "reindexed":
                print(
                    f"  ok    {outcome['document_id']}  {outcome['chunks']} chunks  "
                    f"{outcome['duration_ms']}ms  ({outcome.get('previous_signature')} -> "
                    f"{outcome.get('signature')})"
                )
            else:
                print(
                    f"  fail  {outcome['document_id']}  {outcome['error']}  "
                    f"(previous state kept: {outcome.get('previous_signature')})",
                    file=sys.stderr,
                )

        summary = reindex_documents(
            db, targets, batch_size=args.batch_size, progress=progress
        )
        print(
            f"\nprocessed={summary['processed']} succeeded={summary['succeeded']} "
            f"failed={summary['failed']}"
        )
        return 0 if summary["failed"] == 0 else 1
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
