"""
FastAPI backend with typed schemas and live Server-Sent Events (SSE) streaming.

Endpoints:
- `GET  /`                -> Interactive Turkish Chat Web UI
- `GET  /health`          -> Liveness check
- `GET  /api/status`      -> Runtime device, active model, LoRA status, indexed chunks
- `GET  /api/cv`          -> Parsed sections of Melih Yılman's CV
- `POST /api/chat`        -> Synchronous JSON chat endpoint
- `POST /api/chat/stream` -> Real-time SSE token-by-token streaming endpoint
"""

from __future__ import annotations

import json
import logging
from threading import Lock
from typing import Any, Iterator, Literal
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from src.agent import MelihLocalLLMAgent
from src.config import DEFAULT_BASE_MODEL_ID, PATHS, PERSONA_NAME, PERSONA_TITLE


logger = logging.getLogger(__name__)

app = FastAPI(
    title=f"{PERSONA_NAME} — Interactive CV Assistant",
    description=(
        f"First-person Turkish CV Assistant powered by {DEFAULT_BASE_MODEL_ID}, "
        "pure-PyTorch Hybrid RAG (BM25 + RRF), 3-layer guardrails, and SSE streaming."
    ),
    version="2.2.0",
)

_agent: MelihLocalLLMAgent | None = None
_agent_lock = Lock()


def get_agent(load_model: bool = True) -> MelihLocalLLMAgent:
    """Thread-safe lazy singleton for `MelihLocalLLMAgent`."""
    global _agent
    if _agent is None:
        with _agent_lock:
            if _agent is None:
                _agent = MelihLocalLLMAgent(load_model=load_model)
    if load_model and _agent.model is None:
        _agent.load_weights()
    return _agent


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1500)
    history: list[ChatMessage] = Field(default_factory=list, max_length=20)
    banned_words: list[str] = Field(default_factory=list, max_length=20)
    mode: Literal["melih_lora", "base_untrained"] = "melih_lora"


class HealthResponse(BaseModel):
    status: Literal["healthy"]


class StatusResponse(BaseModel):
    persona: str
    title: str
    device: str
    base_model: str
    lora_adapter_ready: bool
    adapter_size_mb: float | None = None
    trainable_pct: float | None = None
    chunks_indexed: int
    embed_backend: str


class CVSectionSchema(BaseModel):
    chunk_id: str
    section: str
    title: str
    text: str


class CVResponse(BaseModel):
    cv_file: str
    sections: list[CVSectionSchema]


class TraceStepSchema(BaseModel):
    step: int
    stage: str
    detail: str


class RetrievedChunkSchema(BaseModel):
    chunk_id: str
    title: str
    section: str
    text: str
    rrf_score: float
    vector_score: float
    vector_rank: int
    bm25_score: float
    bm25_rank: int


class ChatResponse(BaseModel):
    question: str
    answer: str
    mode: str
    blocked: bool
    device: str
    model_name: str
    embed_backend: str
    logit_interventions: int
    citations: list[str]
    retrieved_chunks: list[RetrievedChunkSchema]
    trace: list[TraceStepSchema]


def _load_training_metadata() -> dict[str, Any]:
    if not PATHS.training_history.exists():
        return {}
    try:
        return json.loads(PATHS.training_history.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not parse %s: %s", PATHS.training_history, exc)
        return {}


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    return HealthResponse(status="healthy")


@app.get("/", include_in_schema=False)
def serve_home() -> FileResponse:
    if not PATHS.web_index.exists():
        raise HTTPException(status_code=404, detail="web/index.html not found")
    return FileResponse(PATHS.web_index)


@app.get("/api/status", response_model=StatusResponse)
def api_status() -> StatusResponse:
    agent = get_agent(load_model=False)
    train_meta = _load_training_metadata()
    return StatusResponse(
        persona=PERSONA_NAME,
        title=PERSONA_TITLE,
        device=agent.device.type.upper(),
        base_model=agent.base_model_id,
        lora_adapter_ready=(agent.adapter_dir / "adapter_config.json").exists(),
        adapter_size_mb=train_meta.get("adapter_size_mb"),
        trainable_pct=train_meta.get("trainable_pct"),
        chunks_indexed=len(agent.cv_index.chunks),
        embed_backend=agent.cv_index.embedder.backend_used,
    )


@app.get("/api/cv", response_model=CVResponse)
def api_cv_sections() -> CVResponse:
    agent = get_agent(load_model=False)
    return CVResponse(
        cv_file=agent.cv_index.tr_md_path.name,
        sections=[CVSectionSchema(**chunk.to_dict()) for chunk in agent.cv_index.chunks],
    )


@app.post("/api/chat", response_model=ChatResponse)
def api_chat(req: ChatRequest) -> ChatResponse:
    # Delay model weight load until agent decides whether guardrails short-circuit the turn.
    agent = get_agent(load_model=False)
    reply = agent.ask(
        question=req.message,
        history=[msg.model_dump() for msg in req.history],
        banned_words=req.banned_words,
        mode=req.mode,
    )
    return ChatResponse(**reply.to_dict())


@app.post("/api/chat/stream")
def api_chat_stream(req: ChatRequest) -> StreamingResponse:
    """Streams generation events live as Server-Sent Events (SSE)."""
    agent = get_agent(load_model=False)

    def event_generator() -> Iterator[str]:
        try:
            for event in agent.ask_stream(
                question=req.message,
                history=[msg.model_dump() for msg in req.history],
                banned_words=req.banned_words,
                mode=req.mode,
            ):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as exc:  # pragma: no cover - defensive SSE error boundary
            logger.exception("Error while streaming chat response")
            payload = {"type": "error", "detail": str(exc)}
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
