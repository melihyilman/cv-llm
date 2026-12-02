"""
Local PyTorch Inference & Live Streaming Engine for Melih Yılman's CV Digital Twin (`Qwen/Qwen3-4B`).

Features:
- Powered by `Qwen/Qwen3-4B` (with optional locally fine-tuned LoRA adapter `adapters/melih-cv-lora/`
  matching the active base model). Runs natively on Apple Silicon (`MPS`) locally and
  Hugging Face Spaces **ZeroGPU (Free)** in production!
- Official Qwen3 non-thinking mode (`enable_thinking=False`) + recommended sampling
  (`temperature=0.5, top_p=0.85, top_k=20`) for spotless, natural, 1st-person Turkish.
- 3-Layer Production Guardrails:
  1. Prompt Injection Blocker (`check_input`)
  2. Deterministic Salary/Compensation Policy Guardrail (`check_policy` -> `melihyilman@gmail.com`)
  3. Boundary-Safe `-inf` `BannedWordsLogitsProcessor` during `model.generate()`
- Real Token-by-Token Streaming via `transformers.TextIteratorStreamer`.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import json
from pathlib import Path
from threading import Thread
from typing import Any, Iterator
from peft import PeftModel
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessorList,
    TextIteratorStreamer,
)

from src.cv_index import CVHybridIndex
from src.guardrails import BannedWordsLogitsProcessor, CVGuardrails


ROOT_DIR = Path(__file__).resolve().parent.parent
ADAPTER_DIR = ROOT_DIR / "adapters" / "melih-cv-lora"
BASE_MODEL_ID = "Qwen/Qwen3-4B"


def get_compute_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class TraceStep:
    step: int
    stage: str
    detail: str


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


class MelihLocalLLMAgent:
    """Dual-mode (`melih_lora` vs `base_untrained`) PyTorch Inference & Streaming Engine."""

    def __init__(
        self,
        adapter_dir: Path = ADAPTER_DIR,
        base_model_id: str = BASE_MODEL_ID,
        load_model: bool = True,
    ) -> None:
        self.adapter_dir = adapter_dir
        self.base_model_id = base_model_id
        self.device = get_compute_device()
        self.cv_index = CVHybridIndex()
        self.guardrails = CVGuardrails()

        self.tokenizer: AutoTokenizer | None = None
        self.model: Any = None
        self.has_lora_adapter: bool = False

        if load_model:
            self.load_weights()

    def _adapter_matches_base(self) -> bool:
        cfg_path = self.adapter_dir / "adapter_config.json"
        if not cfg_path.exists():
            return False
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            return cfg.get("base_model_name_or_path") == self.base_model_id
        except Exception:
            return False

    def load_weights(self) -> None:
        if self.model is not None:
            return
        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype = torch.bfloat16
        base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model_id,
            dtype=dtype,
        ).to(self.device)

        if self._adapter_matches_base():
            self.model = PeftModel.from_pretrained(base_model, str(self.adapter_dir))
            self.has_lora_adapter = True
        else:
            self.model = base_model
            self.has_lora_adapter = False

        self.model.eval()

    def _prepare_turn(
        self,
        question: str,
        history: list[dict[str, str]],
        mode: str,
    ) -> tuple[
        list[dict[str, str]],
        list[str],
        list[dict[str, Any]],
        list[TraceStep],
        str | None,
        bool,
    ]:
        trace: list[TraceStep] = []
        step = 1

        # 1. Input Guardrail (Prompt Injection)
        is_safe, refusal = self.guardrails.check_input(question)
        if not is_safe and refusal:
            trace.append(TraceStep(step, "Input Guardrail", "Prompt Injection girişimi engellendi."))
            return [], [], [], trace, refusal, True
        trace.append(TraceStep(step, "Input Guardrail", "Girdi güvenli (Prompt Injection yok)."))
        step += 1

        use_rag_persona = mode != "base_untrained"

        # 2. Deterministic Salary / Compensation Policy Guardrail
        if use_rag_persona:
            policy_reply = self.guardrails.check_policy(question)
            if policy_reply is not None:
                trace.append(
                    TraceStep(
                        step,
                        "Policy Guardrail",
                        "Maaş/ücret sorusu yakalandı -> halüsinasyon riski olmadan melihyilman@gmail.com adresine yönlendirildi.",
                    )
                )
                return [], ["İletişim & Politika"], [], trace, policy_reply, False

        # 3. Hybrid RAG over Melih's Natural Turkish CV
        hits = self.cv_index.search(question, top_k=3) if use_rag_persona else []
        citations = [h.chunk.title for h in hits]
        retrieved_payload = [
            {
                "chunk_id": h.chunk.chunk_id,
                "title": h.chunk.title,
                "section": h.chunk.section,
                "text": h.chunk.text,
                "rrf_score": round(h.rrf_score, 4),
                "vector_score": round(h.vector_score, 3),
                "vector_rank": h.vector_rank,
                "bm25_score": round(h.bm25_score, 2),
                "bm25_rank": h.bm25_rank,
            }
            for h in hits
        ]

        messages: list[dict[str, str]] = []
        if use_rag_persona:
            trace.append(
                TraceStep(
                    step,
                    "Hybrid RAG",
                    f"PyTorch Dense + BM25 + RRF ile {len(hits)} CV bölümü bulundu -> #1: [{hits[0].chunk.title}] (RRF={hits[0].rrf_score:.4f})",
                )
            )
            profile_chunk = next(
                (c for c in self.cv_index.chunks if "Özet" in c.title), None
            )
            selected_chunks = []
            seen_ids: set[str] = set()
            if profile_chunk is not None:
                selected_chunks.append(profile_chunk)
                seen_ids.add(profile_chunk.chunk_id)
            for h in hits[:3]:
                if h.chunk.chunk_id not in seen_ids:
                    selected_chunks.append(h.chunk)
                    seen_ids.add(h.chunk.chunk_id)

            rag_context = "\n\n".join(
                f"[{c.title}]\n{c.text}" for c in selected_chunks
            )
            system_instruction = (
                "Sen Melih Yılman olarak konuşuyorsun. Karşındaki kişiyle sohbet eder gibi doğal, samimi, akıcı "
                "ve kusursuz imlalı bir TÜRKÇE ile 1. tekil şahıs ('Ben', 'Benim') olarak cevap ver. "
                "Sadece aşağıda verilen CV Bilgilerim içindeki tarihleri, şirketleri ve teknolojileri kullan; "
                "listede olmayan hiçbir şey uydurma. Şirket içi AI ve otomasyon flow'unu (Kibana watcher/alert, "
                "SonarQube eklentisi otomatik fix, Jira ticket'ları üzerinden n8n otomasyonu) sadece Hadi Bank'ta "
                "yaptığını unutma. 'Kendini tanıt / kendinden bahset' gibi genel sorularda sadece üst seviye kariyer "
                "özeti ver; özel olarak KYC/entegrasyon sorulmadıkça ArkSigner veya Enqura gibi alt ürün adlarına girme. "
                "Kısa, öz ve insansı (3-5 cümle) cevap ver."
            )
            messages.append({"role": "system", "content": system_instruction})
            for turn in history[-4:]:
                if turn.get("role") in ("user", "assistant") and turn.get("content"):
                    messages.append({"role": turn["role"], "content": turn["content"]})
            messages.append(
                {
                    "role": "user",
                    "content": f"CV Bilgilerim:\n{rag_context}\n\nSoru: {question}",
                }
            )
        else:
            trace.append(
                TraceStep(
                    step,
                    "Base Model Modu",
                    "CV RAG & Persona KAPALI — ham Qwen3-4B çalıştırılıyor.",
                )
            )
            messages.append(
                {"role": "system", "content": "Yardımcı bir yapay zeka asistanısın. Sadece Türkçe cevap ver."}
            )
            messages.append({"role": "user", "content": question})

        return messages, citations, retrieved_payload, trace, None, False

    def ask_stream(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        banned_words: list[str] | None = None,
        mode: str = "melih_lora",
        max_new_tokens: int = 240,
    ) -> Iterator[dict[str, Any]]:
        chat_history = history or []
        banned = [w.strip() for w in (banned_words or []) if w.strip()]
        use_rag_persona = mode != "base_untrained"

        messages, citations, retrieved_payload, trace, early_reply, blocked = (
            self._prepare_turn(question, chat_history, mode)
        )

        active_model_label = (
            "guardrail-blocked"
            if blocked
            else (
                "policy-guardrail (melihyilman@gmail.com)"
                if early_reply is not None
                else (
                    f"{self.base_model_id} + melih-cv-lora"
                    if (use_rag_persona and self.has_lora_adapter)
                    else (
                        f"{self.base_model_id} + Hybrid RAG"
                        if use_rag_persona
                        else f"{self.base_model_id} (BASE EĞİTİMSİZ)"
                    )
                )
            )
        )

        yield {
            "type": "meta",
            "mode": mode,
            "blocked": blocked,
            "device": self.device.type.upper(),
            "model_name": active_model_label,
            "embed_backend": self.cv_index.embedder.backend_used,
            "citations": citations,
            "retrieved_chunks": retrieved_payload,
            "trace": [
                {"step": t.step, "stage": t.stage, "detail": t.detail} for t in trace
            ],
        }

        if early_reply is not None:
            for word in early_reply.split(" "):
                yield {"type": "token", "text": word + " "}
            yield {
                "type": "done",
                "answer": early_reply,
                "logit_interventions": 0,
                "blocked": blocked,
            }
            return

        self.load_weights()
        assert self.tokenizer is not None and self.model is not None

        # Official Qwen3 non-thinking chat template
        try:
            prompt_text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt_text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.device)
        prompt_len = inputs["input_ids"].shape[1]

        logits_processors = LogitsProcessorList()
        ban_proc: BannedWordsLogitsProcessor | None = None
        if banned:
            ban_proc = BannedWordsLogitsProcessor(
                self.tokenizer, banned, prompt_length=prompt_len
            )
            logits_processors.append(ban_proc)

        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        # Official Qwen3 non-thinking sampling parameters (zero greedy glitches!)
        gen_kwargs = {
            **inputs,
            "max_new_tokens": max_new_tokens,
            "do_sample": True,
            "temperature": 0.5,
            "top_p": 0.85,
            "top_k": 20,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "logits_processor": logits_processors,
            "streamer": streamer,
        }

        def _run_gen() -> None:
            with torch.no_grad():
                if self.has_lora_adapter and not use_rag_persona:
                    with self.model.disable_adapter():
                        self.model.generate(**gen_kwargs)
                else:
                    self.model.generate(**gen_kwargs)

        thread = Thread(target=_run_gen, daemon=True)
        thread.start()

        full_parts: list[str] = []
        for token_chunk in streamer:
            if token_chunk:
                full_parts.append(token_chunk)
                yield {"type": "token", "text": token_chunk}

        thread.join()
        interventions = ban_proc.interventions if ban_proc else 0
        final_trace = list(trace)
        final_trace.append(
            TraceStep(
                len(final_trace) + 1,
                "PyTorch Streaming",
                f"{self.device.type.upper()} üzerinde `{active_model_label}` ile canlı üretildi.",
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
            "answer": "".join(full_parts).strip(),
            "logit_interventions": interventions,
            "blocked": False,
            "trace": [
                {"step": t.step, "stage": t.stage, "detail": t.detail}
                for t in final_trace
            ],
        }

    def ask(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
        banned_words: list[str] | None = None,
        mode: str = "melih_lora",
        max_new_tokens: int = 240,
    ) -> AgentReply:
        meta: dict[str, Any] = {}
        done_ev: dict[str, Any] = {}
        for ev in self.ask_stream(
            question=question,
            history=history,
            banned_words=banned_words,
            mode=mode,
            max_new_tokens=max_new_tokens,
        ):
            if ev["type"] == "meta":
                meta = ev
            elif ev["type"] == "done":
                done_ev = ev

        trace_items = done_ev.get("trace", meta.get("trace", []))
        return AgentReply(
            question=question,
            answer=done_ev.get("answer", ""),
            mode=mode,
            blocked=bool(meta.get("blocked", False)),
            device=str(meta.get("device", self.device.type.upper())),
            model_name=str(meta.get("model_name", "")),
            embed_backend=str(meta.get("embed_backend", "")),
            logit_interventions=int(done_ev.get("logit_interventions", 0)),
            citations=list(meta.get("citations", [])),
            retrieved_chunks=list(meta.get("retrieved_chunks", [])),
            trace=[
                TraceStep(t["step"], t["stage"], t["detail"]) for t in trace_items
            ],
        )
