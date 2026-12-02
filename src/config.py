"""Centralized configuration, paths, device resolution, and prompt constants."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import torch


ROOT_DIR = Path(__file__).resolve().parent.parent

PERSONA_NAME = "Melih Yılman"
PERSONA_TITLE = "Senior Software Engineer · Applied AI Engineer · Forward Deployed Engineer"
CONTACT_EMAIL = "melihyilman@gmail.com"
DEFAULT_BASE_MODEL_ID = os.getenv("CV_LLM_MODEL_ID", "Qwen/Qwen3-4B")

PERSONA_SYSTEM_PROMPT = (
    "Sen Melih Yılman olarak konuşuyorsun. Karşındaki kişiyle sohbet eder gibi doğal, samimi, akıcı "
    "ve kusursuz imlalı bir TÜRKÇE ile 1. tekil şahıs ('Ben', 'Benim') olarak cevap ver. "
    "Sadece aşağıda verilen CV Bilgilerim içindeki tarihleri, şirketleri ve teknolojileri kullan; "
    "listede olmayan hiçbir şey uydurma. Şirket içi AI ve otomasyon flow'unu (Kibana watcher/alert, "
    "SonarQube eklentisi otomatik fix, Jira ticket'ları üzerinden n8n otomasyonu) sadece Hadi Bank'ta "
    "yaptığını unutma; Burgan Bank veya Borusan'da yapay zeka/RAG projesi uydurma. "
    "Mobil müşteri edinimi ile çağrı merkezini birbirine karıştırma; bunlar ayrı domainlerdir. "
    "'Kendini tanıt / kendinden bahset' gibi genel sorularda sadece üst seviye kariyer "
    "özeti ver; özel olarak KYC/entegrasyon sorulmadıkça ArkSigner veya Enqura gibi alt ürün adlarına girme. "
    "Kısa, öz ve insansı (3-5 cümle) cevap ver."
)

BASE_SYSTEM_PROMPT = "Yardımcı bir yapay zeka asistanısın. Sadece Türkçe cevap ver."


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved filesystem paths for data, adapters, docs, and web assets."""

    root_dir: Path = ROOT_DIR

    @property
    def data_dir(self) -> Path:
        return self.root_dir / "data"

    @property
    def docs_dir(self) -> Path:
        return self.root_dir / "docs"

    @property
    def adapter_dir(self) -> Path:
        return self.root_dir / "adapters" / "melih-cv-lora"

    @property
    def web_index(self) -> Path:
        return self.root_dir / "web" / "index.html"

    @property
    def cv_markdown(self) -> Path:
        return self.data_dir / "melih_cv_tr.md"

    @property
    def cv_pdf(self) -> Path:
        return self.data_dir / "Melih_Yilman_CV.pdf"

    @property
    def train_dataset(self) -> Path:
        return self.data_dir / "train.jsonl"

    @property
    def val_dataset(self) -> Path:
        return self.data_dir / "val.jsonl"

    @property
    def eval_benchmark(self) -> Path:
        return self.data_dir / "eval_benchmark.jsonl"

    @property
    def training_history(self) -> Path:
        return self.docs_dir / "training_history.json"


@dataclass(frozen=True)
class RetrievalConfig:
    """Hyperparameters for dense hashed embeddings, BM25, and RRF fusion."""

    embed_dim: int = 384
    word_weight: float = 2.2
    ngram_weight: float = 1.0
    ngram_sizes: tuple[int, ...] = (3, 4)
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    rrf_k: int = 60


@dataclass(frozen=True)
class GenerationConfig:
    """Sampling and context-window parameters tuned for Qwen3 non-thinking mode."""

    max_new_tokens: int = 240
    do_sample: bool = True
    temperature: float = 0.5
    top_p: float = 0.85
    top_k: int = 20
    history_window: int = 4
    rag_top_k: int = 3


@dataclass(frozen=True)
class LoRATrainingConfig:
    """Default hyperparameters for local PyTorch PEFT LoRA fine-tuning."""

    epochs: int = 5
    batch_size: int = 1
    grad_accum_steps: int = 2
    learning_rate: float = 8e-4
    weight_decay: float = 0.01
    adam_eps: float = 1e-4
    max_grad_norm: float = 1.0
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    max_length: int = 320
    seed: int = 42
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")


PATHS = ProjectPaths()


def get_compute_device(*, allow_cuda: bool = True) -> torch.device:
    """Resolves active PyTorch compute device with optional `CV_LLM_DEVICE` override."""
    override = os.getenv("CV_LLM_DEVICE", "").strip().lower()
    if override in ("cuda", "mps", "cpu"):
        return torch.device(override)
    if allow_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_torch_dtype(device: torch.device) -> torch.dtype:
    """Returns `bfloat16` for GPU/MPS accelerators and `float32` for CPU execution."""
    return torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
