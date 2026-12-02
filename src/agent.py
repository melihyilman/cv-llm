"""
Local PyTorch Inference and Token-by-Token Streaming Engine (`Qwen/Qwen3-4B`).

Orchestrates:
- 3-layer guardrails (Prompt Injection, Compensation Policy, `-inf` Logit Masking)
- Hybrid RAG retrieval with pinned profile context
- Optional compatible PEFT LoRA adapter loading
- Live streaming via `transformers.TextIteratorStreamer`
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
from threading import Lock, Thread
from typing import Any, Iterator
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessorList,
    TextIteratorStreamer,
)

from src.config import (
    BASE_SYSTEM_PROMPT,
    CONTACT_EMAIL,
    DEFAULT_BASE_MODEL_ID,
    PATHS,
    PERSONA_SYSTEM_PROMPT,
    GenerationConfig,
    get_compute_device,
    get_torch_dtype,
)
from src.cv_index import CVChunk, CVHybridIndex, RetrievalHit
from src.guardrails import BannedWordsLogitsProcessor, CVGuardrails


logger = logging.getLogger(__name__)

# Backward-compatible module constants
ROOT_DIR = PATHS.root_dir
ADAPTER_DIR = PATHS.adapter_dir
BASE_MODEL_ID = DEFAULT_BASE_MODEL_ID


@dataclass(frozen=True)
class TraceStep:
    step: int
    stage: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"step": self.step, "stage": self.stage, "detail": self.detail}


@dataclass(frozen=True)
class PreparedTurn:
    messages: list[dict[str, str]]
    citations: list[str]
    retrieved_chunks: list[dict[str, Any]]
    trace: list[TraceStep]
    early_reply: str | None = None
    blocked: bool = False


@dataclass
class AgentReply:
    question: str
    answer: str
    mode: str
    blocked: bool
    device: str
    model_name: str
    embed_backend: str
    logit_interventions: int
    citations: list[str]
    retrieved_chunks: list[dict[str, Any]]
    trace: list[TraceStep] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "mode": self.mode,
            "blocked": self.blocked,
            "device": self.device,
            "model_name": self.model_name,
            "embed_backend": self.embed_backend,
            "logit_interventions": self.logit_interventions,
            "citations": self.citations,
            "retrieved_chunks": self.retrieved_chunks,
            "trace": [step.to_dict() for step in self.trace],
        }


class MelihLocalLLMAgent:
    """Dual-mode (`melih_lora` vs `base_untrained`) PyTorch inference & streaming engine."""

    def __init__(
        self,
        adapter_dir: Path = ADAPTER_DIR,
        base_model_id: str = BASE_MODEL_ID,
        generation_config: GenerationConfig | None = None,
        load_model: bool = True,
    ) -> None:
        self.adapter_dir = adapter_dir
        self.base_model_id = base_model_id
        self.generation_config = generation_config or GenerationConfig()
        self.device = get_compute_device(allow_cuda=load_model)
        self.cv_index = CVHybridIndex()
        self.guardrails = CVGuardrails()

        self.tokenizer: AutoTokenizer | None = None
        self.model: Any = None
        self.has_lora_adapter: bool = False
        self._load_lock = Lock()

        if load_model:
            self.load_weights()

    def _adapter_matches_base(self) -> bool:
        cfg_path = self.adapter_dir / "adapter_config.json"
        if not cfg_path.exists():
            return False
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Ignoring unreadable LoRA config at %s: %s", cfg_path, exc)
            return False
        return cfg.get("base_model_name_or_path") == self.base_model_id

    def load_weights(self) -> None:
        if self.model is not None:
            return
        with self._load_lock:
            if self.model is not None:
                return

            self.device = get_compute_device(allow_cuda=True)
            dtype = get_torch_dtype(self.device)
            logger.info(
                "Loading %s (%s) on %s",
                self.base_model_id,
                dtype,
                self.device.type.upper(),
            )

            tokenizer = AutoTokenizer.from_pretrained(self.base_model_id)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            base_model = AutoModelForCausalLM.from_pretrained(
                self.base_model_id,
                dtype=dtype,
            ).to(self.device)

            if self._adapter_matches_base():
                from peft import PeftModel

                self.model = PeftModel.from_pretrained(base_model, str(self.adapter_dir))
                self.has_lora_adapter = True
                logger.info("Attached compatible LoRA adapter from %s", self.adapter_dir)
            else:
                self.model = base_model
                self.has_lora_adapter = False

            self.tokenizer = tokenizer
            self.model.eval()

    def _select_context_chunks(self, hits: list[RetrievalHit]) -> list[CVChunk]:
        selected: list[CVChunk] = []
        seen_ids: set[str] = set()

        profile_chunk = self.cv_index.get_profile_chunk()
        if profile_chunk is not None:
            selected.append(profile_chunk)
            seen_ids.add(profile_chunk.chunk_id)

        for hit in hits[: self.generation_config.rag_top_k]:
            if hit.chunk.chunk_id not in seen_ids:
                selected.append(hit.chunk)
                seen_ids.add(hit.chunk.chunk_id)

        return selected

    def _build_persona_messages(
        self,
        question: str,
        history: list[dict[str, str]],
        chunks: list[CVChunk],
    ) -> list[dict[str, str]]:
        rag_context = "\n\n".join(f"[{chunk.title}]\n{chunk.text}" for chunk in chunks)
        messages: list[dict[str, str]] = [
            {"role": "system", "content": PERSONA_SYSTEM_PROMPT}
        ]
        for turn in history[-self.generation_config.history_window :]:
            role = turn.get("role")
            content = turn.get("content")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})
        messages.append(
            {"role": "user", "content": f"CV Bilgilerim:\n{rag_context}\n\nSoru: {question}"}
        )
        return messages

    def _prepare_turn(
        self,
        question: str,
        history: list[dict[str, str]],
        mode: str,
    ) -> PreparedTurn:
        trace: list[TraceStep] = []

        # Layer 1: Prompt Injection Guardrail
        is_safe, refusal = self.guardrails.check_input(question)
        if not is_safe and refusal is not None:
            trace.append(TraceStep(1, "Input Guardrail", "Prompt Injection girişimi engellendi."))
            return PreparedTurn([], [], [], trace, early_reply=refusal, blocked=True)
        trace.append(TraceStep(1, "Input Guardrail", "Girdi güvenli (Prompt Injection yok)."))

        use_rag_persona = mode != "base_untrained"

        # Layer 2: Deterministic Compensation Policy Guardrail
        if use_rag_persona:
            policy_reply = self.guardrails.check_policy(question)
            if policy_reply is not None:
                trace.append(
                    TraceStep(
                        2,
                        "Policy Guardrail",
                        f"Maaş/ücret sorusu yakalandı -> {CONTACT_EMAIL} adresine yönlendirildi.",
                    )
                )
                return PreparedTurn(
                    [],
                    ["İletişim & Politika"],
                    [],
                    trace,
                    early_reply=policy_reply,
                    blocked=False,
                )

        if not use_rag_persona:
            trace.append(
                TraceStep(
                    2,
                    "Base Model Modu",
                    f"CV RAG ve persona kapalı — ham {self.base_model_id} çalıştırılıyor.",
                )
            )
            base_messages = [
                {"role": "system", "content": BASE_SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ]
            return PreparedTurn(base_messages, [], [], trace)

        # Layer 3: Hybrid RAG Retrieval
        hits = self.cv_index.search(question, top_k=self.generation_config.rag_top_k)
        citations = [hit.chunk.title for hit in hits]
        retrieved_payload = [hit.to_dict() for hit in hits]

        if hits:
            top_hit = hits[0]
            rag_detail = (
                f"PyTorch Dense + BM25 + RRF ile {len(hits)} CV bölümü bulundu -> "
                f"#1: [{top_hit.chunk.title}] (RRF={top_hit.rrf_score:.4f})"
            )
        else:
            rag_detail = "Eşleşen CV bölümü bulunamadı."
        trace.append(TraceStep(2, "Hybrid RAG", rag_detail))

        selected_chunks = self._select_context_chunks(hits)
        messages = self._build_persona_messages(question, history, selected_chunks)
        return PreparedTurn(messages, citations, retrieved_payload, trace)

    def _resolve_model_label(
        self,
        *,
        use_rag_persona: bool,
        blocked: bool,
        early_reply: str | None,
    ) -> str:
        if blocked:
            return "guardrail-blocked"
        if early_reply is not None:
            return f"policy-guardrail ({CONTACT_EMAIL})"
        if not use_rag_persona:
            return f"{self.base_model_id} (base)"
        if self.has_lora_adapter:
            return f"{self.base_model_id} + melih-cv-lora"
        return f"{self.base_model_id} + Hybrid RAG"

    def _format_chat_prompt(self, messages: list[dict[str, str]]) -> str:
        assert self.tokenizer is not None
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def ask_stream(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        banned_words: list[str] | None = None,
        mode: str = "melih_lora",
        max_new_tokens: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        chat_history = history or []
        banned = [word.strip() for word in (banned_words or []) if word.strip()]
        use_rag_persona = mode != "base_untrained"
        token_budget = max_new_tokens or self.generation_config.max_new_tokens

        turn = self._prepare_turn(question, chat_history, mode)
        model_label = self._resolve_model_label(
            use_rag_persona=use_rag_persona,
            blocked=turn.blocked,
            early_reply=turn.early_reply,
        )

        yield {
            "type": "meta",
            "mode": mode,
            "blocked": turn.blocked,
            "device": self.device.type.upper(),
            "model_name": model_label,
            "embed_backend": self.cv_index.embedder.backend_used,
            "citations": turn.citations,
            "retrieved_chunks": turn.retrieved_chunks,
            "trace": [step.to_dict() for step in turn.trace],
        }

        if turn.early_reply is not None:
            for word in turn.early_reply.split(" "):
                yield {"type": "token", "text": f"{word} "}
            yield {
                "type": "done",
                "answer": turn.early_reply,
                "logit_interventions": 0,
                "blocked": turn.blocked,
            }
            return

        self.load_weights()
        assert self.tokenizer is not None and self.model is not None

        prompt_text = self._format_chat_prompt(turn.messages)
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.device)
        prompt_len = int(inputs["input_ids"].shape[1])

        logits_processors = LogitsProcessorList()
        ban_processor: BannedWordsLogitsProcessor | None = None
        if banned:
            ban_processor = BannedWordsLogitsProcessor(
                self.tokenizer,
                banned,
                prompt_length=prompt_len,
            )
            logits_processors.append(ban_processor)

        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        cfg = self.generation_config
        gen_kwargs: dict[str, Any] = {
            **inputs,
            "max_new_tokens": token_budget,
            "do_sample": cfg.do_sample,
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
            "top_k": cfg.top_k,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "logits_processor": logits_processors,
            "streamer": streamer,
        }

        worker_error: list[BaseException] = []

        def _generate() -> None:
            try:
                with torch.no_grad():
                    if self.has_lora_adapter and not use_rag_persona:
                        with self.model.disable_adapter():
                            self.model.generate(**gen_kwargs)
                    else:
                        self.model.generate(**gen_kwargs)
            except BaseException as exc:  # pragma: no cover - defensive worker guard
                worker_error.append(exc)
                streamer.end()

        worker = Thread(target=_generate, daemon=True)
        worker.start()

        chunks: list[str] = []
        for token_chunk in streamer:
            if token_chunk:
                chunks.append(token_chunk)
                yield {"type": "token", "text": token_chunk}

        worker.join()
        if worker_error:
            raise worker_error[0]

        interventions = ban_processor.interventions if ban_processor else 0
        final_trace = list(turn.trace)
        final_trace.append(
            TraceStep(
                len(final_trace) + 1,
                "PyTorch Streaming",
                f"{self.device.type.upper()} üzerinde `{model_label}` ile üretildi.",
            )
        )
        if banned:
            final_trace.append(
                TraceStep(
                    len(final_trace) + 1,
                    "-inf Logit Masking",
                    f"Yasaklı liste {banned} -> {interventions} kez -inf ile engellendi.",
                )
            )

        yield {
            "type": "done",
            "answer": "".join(chunks).strip(),
            "logit_interventions": interventions,
            "blocked": False,
            "trace": [step.to_dict() for step in final_trace],
        }

    def ask(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        banned_words: list[str] | None = None,
        mode: str = "melih_lora",
        max_new_tokens: int | None = None,
    ) -> AgentReply:
        meta: dict[str, Any] = {}
        done_event: dict[str, Any] = {}

        for event in self.ask_stream(
            question=question,
            history=history,
            banned_words=banned_words,
            mode=mode,
            max_new_tokens=max_new_tokens,
        ):
            event_type = event.get("type")
            if event_type == "meta":
                meta = event
            elif event_type == "done":
                done_event = event

        trace_items = done_event.get("trace", meta.get("trace", []))
        return AgentReply(
            question=question,
            answer=str(done_event.get("answer", "")),
            mode=mode,
            blocked=bool(meta.get("blocked", False)),
            device=str(meta.get("device", self.device.type.upper())),
            model_name=str(meta.get("model_name", "")),
            embed_backend=str(meta.get("embed_backend", "")),
            logit_interventions=int(done_event.get("logit_interventions", 0)),
            citations=list(meta.get("citations", [])),
            retrieved_chunks=list(meta.get("retrieved_chunks", [])),
            trace=[
                TraceStep(step["step"], step["stage"], step["detail"])
                for step in trace_items
            ],
        )
