from fastapi import APIRouter

from app.api.v1.auth import router as auth_router
from app.api.v1.chat import router as chat_router
from app.api.v1.dashboard import router as dashboard_router
from app.api.v1.documents import router as documents_router
from app.api.v1.embeddings import router as embeddings_router
from app.api.v1.evaluation import router as evaluation_router
from app.api.v1.models import router as models_router

api_router = APIRouter()

api_router.include_router(auth_router)
api_router.include_router(documents_router)
api_router.include_router(embeddings_router)
api_router.include_router(chat_router)
api_router.include_router(dashboard_router)
api_router.include_router(evaluation_router)
api_router.include_router(models_router)
