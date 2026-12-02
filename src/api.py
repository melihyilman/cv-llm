"""
FastAPI Backend with Live Token-by-Token SSE Streaming (`/api/chat/stream`).

Endpoints:
- `GET  /`                -> Interactive Turkish Chat Web UI with live streaming
- `GET  /health`          -> Health check
- `GET  /api/status`      -> Active device (MPS/CPU), LoRA status, indexed chunks
- `GET  /api/cv`          -> Parsed sections of Melih's Turkish CV
- `POST /api/chat`        -> Standard JSON chat endpoint
- `POST /api/chat/stream` -> Real-time Server-Sent Events (SSE) token-by-token streaming!
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Literal
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from src.agent import MelihLocalLLMAgent


BASE_DIR = Path(__file__).resolve().parent.parent
WEB_INDEX_PATH = BASE_DIR / "web" / "index.html"
TRAIN_HIST_PATH = BASE_DIR / "docs" / "training_history.json"

app = FastAPI(
    title="Melih Yılman — Self-Trained Turkish AI CV Twin",
    description="First-person Turkish CV Agent powered by locally fine-tuned Qwen2.5-1.5B RAFT-LoRA + Hybrid RAG + Guardrails + Live Streaming.",
    version="2.1.0",
)

_agent: MelihLocalLLMAgent | None = None


def get_agent(load_model: bool = True) -> MelihLocalLLMAgent:
    global _agent
    if _agent is None:
        _agent = MelihLocalLLMAgent(load_model=load_model)
    elif load_model and _agent.model is None:
        _agent.load_weights()
    return _agent


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    history: list[ChatMessage] = Field(default_factory=list)
    banned_words: list[str] = Field(default_factory=list)
    mode: Literal["melih_lora", "base_untrained"] = "melih_lora"


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "healthy"}


@app.get("/", include_in_schema=False)
def serve_home() -> FileResponse:
    if not WEB_INDEX_PATH.exists():
        raise HTTPException(status_code=404, detail="web/index.html not found")
    return FileResponse(WEB_INDEX_PATH)


@app.get("/api/status")
def api_status() -> dict[str, Any]:
    agent = get_agent(load_model=False)
    train_meta = (
        json.loads(TRAIN_HIST_PATH.read_text(encoding="utf-8"))
        if TRAIN_HIST_PATH.exists()
        else {}
    )
    return {
        "persona": "Melih Yılman",
        "title": "Senior Software Engineer | Applied AI Engineer | Forward Deployed Engineer",
        "device": agent.device.type.upper(),
        "base_model": agent.base_model_id,
        "lora_adapter_ready": (agent.adapter_dir / "adapter_config.json").exists(),
        "adapter_size_mb": train_meta.get("adapter_size_mb"),
        "trainable_pct": train_meta.get("trainable_pct"),
        "chunks_indexed": len(agent.cv_index.chunks),
        "embed_backend": agent.cv_index.embedder.backend_used,
    }


@app.get("/api/cv")
def api_cv_sections() -> dict[str, Any]:
    agent = get_agent(load_model=False)
    return {
        "cv_file": agent.cv_index.tr_md_path.name,
        "sections": [
            {
                "chunk_id": c.chunk_id,
                "section": c.section,
                "title": c.title,
                "text": c.text,
            }
            for c in agent.cv_index.chunks
        ],
    }


@app.post("/api/chat")
def api_chat(req: ChatRequest) -> dict[str, Any]:
    agent = get_agent(load_model=True)
    reply = agent.ask(
        question=req.message,
        history=[m.model_dump() for m in req.history],
        banned_words=req.banned_words,
        mode=req.mode,
    )
    return {
        "question": reply.question,
        "answer": reply.answer,
        "mode": reply.mode,
        "blocked": reply.blocked,
        "device": reply.device,
        "model_name": reply.model_name,
        "embed_backend": reply.embed_backend,
        "logit_interventions": reply.logit_interventions,
        "citations": reply.citations,
        "retrieved_chunks": reply.retrieved_chunks,
        "trace": [
            {"step": t.step, "stage": t.stage, "detail": t.detail}
            for t in reply.trace
        ],
    }


@app.post("/api/chat/stream")
def api_chat_stream(req: ChatRequest) -> StreamingResponse:
    """Streams token chunks live as Server-Sent Events (SSE) using `TextIteratorStreamer`."""
    agent = get_agent(load_model=False)

    def event_generator():
        for event in agent.ask_stream(
            question=req.message,
            history=[m.model_dump() for m in req.history],
            banned_words=req.banned_words,
            mode=req.mode,
        ):
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
