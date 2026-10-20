"""GET /models: OpenCode catalogue surfaced for the authenticated frontend.

No secrets are ever included — only model ids, display names, provider ids
and metadata-based pricing classification.
"""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session as DBSession

from app.api.deps import get_current_user
from app.core.config import get_settings
from app.db.session import get_db
from app.models.models import User
from app.services.opencode import OpenCodeClient, OpenCodeError, free_models

router = APIRouter(tags=["models"])


@router.get("/models")
def list_models(db: DBSession = Depends(get_db), user: User = Depends(get_current_user)):
    s = get_settings()
    out: dict = {
        "generation_provider": s.llm_provider,
        "available": False,
        "models": [],
        "free_models": [],
        "error": "",
        "default_model": s.opencode_default_model or "auto",
    }
    if s.llm_provider != "opencode":
        out["error"] = "AI generation is not enabled for this deployment."
        return out
    client = OpenCodeClient(s.opencode_base_url, s.llm_timeout_seconds)
    try:
        catalog = client.list_models(fresh=True)
    except OpenCodeError as e:
        out["error"] = str(e)
        return out
    seen = {m.id for m in catalog}
    out["models"] = [
        {
            "id": m.id,
            "provider_id": m.provider_id,
            "name": m.name,
            "pricing": m.pricing,
        }
        for m in catalog
    ]
    out["free_models"] = [
        m.id for m in free_models(catalog, s.opencode_allowed_models)
    ]
    out["available"] = True
    return out
