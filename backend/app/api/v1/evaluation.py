from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session as DBSession

from app.api.deps import check_rate_limit, require_auth
from app.db.session import get_db
from app.evaluation.framework import load_dataset, run_evaluation
from app.models.models import EvaluationRun
from app.services.model_status import get_settings_public

router = APIRouter(prefix="/evaluation", tags=["evaluation"])


@router.post("/runs", status_code=202)
def start_run(request: Request, db: DBSession = Depends(get_db), user=Depends(require_auth)):
    # Evaluation is synchronous and re-seeds/re-embeds the authored dataset, so
    # repeated calls are bounded by a dedicated per-client rate limit.
    check_rate_limit(request, "evaluation")
    run = run_evaluation(db, user.id)
    return _run_out(run)


@router.get("/runs")
def list_runs(db: DBSession = Depends(get_db), user=Depends(require_auth)):
    runs = (
        db.query(EvaluationRun).filter(EvaluationRun.owner_id == user.id)
        .order_by(EvaluationRun.created_at.desc()).limit(20).all()
    )
    return [_run_out(r) for r in runs]


@router.get("/runs/{run_id}")
def get_run(run_id: str, db: DBSession = Depends(get_db), user=Depends(require_auth)):
    run = db.query(EvaluationRun).filter(EvaluationRun.id == run_id, EvaluationRun.owner_id == user.id).one_or_none()
    if not run:
        from fastapi import HTTPException
        raise HTTPException(404, "Evaluation run not found")
    return _run_out(run)


@router.get("/dataset")
def dataset_info(user=Depends(require_auth)):
    docs, cases = load_dataset()
    return {"documents": len(docs), "cases": len(cases),
            "answerable_cases": sum(1 for c in cases if c.get("answerable", True)),
            "unanswerable_cases": sum(1 for c in cases if not c.get("answerable", True)),
            "models": get_settings_public()}


def _run_out(run: EvaluationRun) -> dict:
    return {
        "id": run.id,
        "created_at": run.created_at.isoformat() if run.created_at else None,
        "dataset_id": run.dataset_id,
        "embedder": run.embedder,
        "retriever_mode": run.retriever_mode,
        "cases_total": run.cases_total,
        "latency_ms_avg": run.latency_ms_avg,
        "results": run.results,
    }
