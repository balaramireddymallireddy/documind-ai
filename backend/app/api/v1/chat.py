import asyncio
import json
import time
from typing import AsyncGenerator

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session as DBSession

from app.api.deps import check_rate_limit, get_current_user, get_owned_collection, get_owned_conversation
from app.core.config import get_settings
from app.db.session import get_db
from app.models.models import Conversation, Message, User
from app.rag.pipeline import answer_question, generate_grounded, no_evidence_answer
from app.rag.providers import ProviderError
from app.rag.pipeline import build_passages, validate_citations
from app.schemas.schemas import ChatIn, ConversationIn, ConversationOut, MessageOut

router = APIRouter(tags=["chat"])


@router.post("/conversations", response_model=ConversationOut, status_code=201)
def create_conversation(payload: ConversationIn, db: DBSession = Depends(get_db), user: User = Depends(get_current_user)):
    col = None
    if payload.collection_id:
        col = get_owned_collection(payload.collection_id, db, user)
    conv = Conversation(owner_id=user.id, title=payload.title[:200], collection_id=col.id if col else None)
    db.add(conv)
    db.commit()
    return ConversationOut(
        id=conv.id, title=conv.title, collection_id=conv.collection_id,
        created_at=conv.created_at.isoformat(), updated_at=conv.updated_at.isoformat(),
    )


@router.get("/conversations", response_model=list[ConversationOut])
def list_conversations(db: DBSession = Depends(get_db), user: User = Depends(get_current_user)):
    convs = db.query(Conversation).filter(Conversation.owner_id == user.id).order_by(Conversation.updated_at.desc()).all()
    return [
        ConversationOut(id=c.id, title=c.title, collection_id=c.collection_id,
                        created_at=c.created_at.isoformat(), updated_at=c.updated_at.isoformat())
        for c in convs
    ]


@router.get("/conversations/{conversation_id}", response_model=ConversationOut)
def get_conversation(conversation_id: str, db: DBSession = Depends(get_db), user: User = Depends(get_current_user)):
    c = get_owned_conversation(conversation_id, db, user)
    return ConversationOut(id=c.id, title=c.title, collection_id=c.collection_id,
                           created_at=c.created_at.isoformat(), updated_at=c.updated_at.isoformat())


@router.get("/conversations/{conversation_id}/messages", response_model=list[MessageOut])
def list_messages(conversation_id: str, db: DBSession = Depends(get_db), user: User = Depends(get_current_user)):
    c = get_owned_conversation(conversation_id, db, user)
    return [
        MessageOut(
            id=m.id, role=m.role, content=m.content, citations=m.citations_json or [],
            retrieval_meta=m.retrieval_meta_json or {}, evidence_sufficient=m.evidence_sufficient,
            created_at=m.created_at.isoformat(),
        )
        for m in c.messages
    ]


@router.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: str, db: DBSession = Depends(get_db), user: User = Depends(get_current_user)):
    c = get_owned_conversation(conversation_id, db, user)
    db.delete(c)
    db.commit()
    return


def _persist_exchange(db: DBSession, conv: Conversation, question: str, result) -> Message:
    um = Message(conversation_id=conv.id, role="user", content=question)
    db.add(um)
    am = Message(
        conversation_id=conv.id, role="assistant", content=result.answer,
        citations_json=result.citations, evidence_sufficient=result.evidence_sufficient,
        retrieval_meta_json={
            "retriever_mode": result.retriever_mode,
            "duration_ms": result.duration_ms,
            "passages": result.passages,
            "model": get_settings().llm_model if get_settings().llm_provider != "mock" else "mock",
            "generation_mode": result.generation_mode,
            "generation_model": result.generation_model,
            "generation_notice": result.generation_notice,
        },
    )
    db.add(am)
    if conv.title in ("", "New conversation"):
        conv.title = question[:120]
    db.commit()
    return am


@router.post("/chat")
def chat(payload: ChatIn, request: Request, db: DBSession = Depends(get_db), user: User = Depends(get_current_user)):
    check_rate_limit(request, "chat")
    if payload.conversation_id:
        conv = get_owned_conversation(payload.conversation_id, db, user)
    else:
        conv = Conversation(owner_id=user.id)
        db.add(conv)
        db.commit()
    history = [{"role": m.role, "content": m.content} for m in conv.messages]
    history = [h for h in history if h["role"] in ("user", "assistant")][-8:][-6:]

    if not payload.stream:
        result = answer_question(db, user.id, payload.question, payload.collection_ids, payload.document_ids, history, model_pref=payload.model)
        am = _persist_exchange(db, conv, payload.question, result)
        out = MessageOut(
            id=am.id, role=am.role, content=am.content, citations=result.citations,
            retrieval_meta=am.retrieval_meta_json, evidence_sufficient=result.evidence_sufficient,
            created_at=am.created_at.isoformat(),
        ).model_dump()
        out["conversation_id"] = conv.id
        return out

    # SSE streaming path
    return StreamingResponse(
        _stream_chat(db, conv, user, payload),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _stream_chat(db: DBSession, conv: Conversation, user: User, payload: ChatIn) -> AsyncGenerator[str, None]:
    def fmt(event: str, data: dict) -> str:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n"

    t0 = time.monotonic()
    try:
        s = get_settings()
        history = [{"role": m.role, "content": m.content} for m in conv.messages]
        history = [h for h in history if h["role"] in ("user", "assistant")][-6:]
        passages = await asyncio.to_thread(
            build_passages, db, user.id, payload.question, payload.collection_ids or None, payload.document_ids or None
        )
        yield fmt("metadata", {
            "conversation_id": conv.id,
            "sources": [{
                "src_index": p.src_index, "chunk_id": p.chunk_id, "document_id": p.document_id,
                "document_name": p.document_name, "page_number": p.page_number,
                "section": p.section, "excerpt": p.text[:400], "similarity": round(p.similarity, 4),
            } for p in passages],
            "sufficient": bool(passages),
        })
        if not passages:
            empty = await asyncio.to_thread(
                no_evidence_answer, db, user.id, payload.collection_ids or None,
                payload.document_ids or None, s.retrieval_mode, t0,
            )
            yield fmt("done", {"answer": empty.answer, "evidence_sufficient": False,
                               "citations": [], "generation_mode": "deterministic",
                               "generation_notice": ""})
            db.add(Message(conversation_id=conv.id, role="user", content=payload.question))
            db.add(Message(
                conversation_id=conv.id, role="assistant",
                content=empty.answer, evidence_sufficient=False,
                retrieval_meta_json={"generation_mode": "deterministic", "gen_error": empty.gen_error},
            ))
            db.commit()
            return

        try:
            raw, gen = await asyncio.to_thread(
                generate_grounded, passages, payload.question, history, payload.model
            )
        except ProviderError:
            yield fmt("error", {"detail": "Generation failed after retries."})
            db.rollback()
            return

        # simulate incremental display of the validated answer stream
        citations, sufficient, clean = validate_citations(raw, passages)
        if gen.generation_notice:
            yield fmt("notice", {"text": gen.generation_notice})
        for tok in clean.split(" "):
            yield fmt("delta", {"text": tok + " "})
        am = Message(
            conversation_id=conv.id, role="assistant", content=clean,
            citations_json=citations, evidence_sufficient=sufficient,
            retrieval_meta_json={"retriever_mode": s.retrieval_mode, "passages": [
                {"src_index": p.src_index, "chunk_id": p.chunk_id, "document_id": p.document_id,
                 "document_name": p.document_name, "page_number": p.page_number, "section": p.section,
                 "similarity": round(p.similarity, 4)} for p in passages
            ], "model": ("mock" if s.llm_provider == "mock" else s.llm_model),
                "generation_mode": gen.generation_mode,
                "generation_model": gen.generation_model,
                "generation_notice": gen.generation_notice},
        )
        um = Message(conversation_id=conv.id, role="user", content=payload.question)
        db.add(um)
        db.add(am)
        if conv.title in ("", "New conversation"):
            conv.title = payload.question[:120]
        db.commit()
        # Persist before signalling completion so the client gets the message
        # id (feedback/retry controls) and never sees a "done" the server
        # failed to store.
        yield fmt("done", {"evidence_sufficient": sufficient, "answer": clean, "citations": citations,
                           "generation_mode": gen.generation_mode, "generation_model": gen.generation_model,
                           "generation_notice": gen.generation_notice, "message_id": am.id})
    except ProviderError as e:
        yield fmt("error", {"detail": str(e)})
        db.rollback()
    except Exception:
        yield fmt("error", {"detail": "Internal error while answering."})
        db.rollback()
