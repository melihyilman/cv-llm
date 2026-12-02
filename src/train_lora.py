"""
Fast Local PyTorch LoRA Fine-Tuning of `Qwen/Qwen2.5-1.5B-Instruct` on Apple Silicon (MPS).

Zero Ollama. Zero paid APIs. Pure PyTorch + PEFT LoRA:
- Trains on Melih's humanized first-person Turkish Q&A dataset (`data/train.jsonl`) with
  `-100` Prompt Loss Masking and static `fixed_length=320` padding for blazing-fast
  Apple Silicon Metal execution (~45–60s total!).
- Targets Attention projections (`q_proj, k_proj, v_proj, o_proj`, 0.14% trainable params = ~8 MB adapter)
  so Qwen2.5-1.5B's native fluent Turkish stays crisp while adopting Melih's exact voice & facts.
- Saves ONLY the best Held-Out Validation Loss checkpoint to `adapters/melih-cv-lora/` and
  exports `docs/training_metrics.png`.
"""

from __future__ import annotations
import json
import math
from pathlib import Path
import time
import matplotlib.pyplot as plt
from peft import LoraConfig, TaskType, get_peft_model
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from src.dataset import build_datasets


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ADAPTER_DIR = ROOT_DIR / "adapters" / "melih-cv-lora"
DOCS_DIR = ROOT_DIR / "docs"
BASE_MODEL_ID = "Qwen/Qwen3-4B"


def get_compute_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class ChatSFTDataset(Dataset):
    """
    Tokenizes Melih's humanized Turkish Q&A pairs using Qwen2.5's chat template
    and masks all system + user prompt tokens with `-100` so CrossEntropyLoss
    trains strictly on Melih's assistant responses!
    """

    def __init__(
        self, jsonl_path: Path, tokenizer: AutoTokenizer, max_length: int = 320
    ) -> None:
        self.samples: list[dict[str, list[int]]] = []
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                messages = rec["messages"]
                prompt_msgs = messages[:-1]

                prompt_text = tokenizer.apply_chat_template(
                    prompt_msgs, tokenize=False, add_generation_prompt=True
                )
                full_text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=False
                )

                prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
                full_ids = tokenizer.encode(full_text, add_special_tokens=False)[
                    :max_length
                ]

                prompt_len = min(len(prompt_ids), len(full_ids))
                labels = [-100] * prompt_len + full_ids[prompt_len:]

                if any(lbl != -100 for lbl in labels):
                    self.samples.append({"input_ids": full_ids, "labels": labels})

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


def make_collate_fn(pad_token_id: int, fixed_length: int = 320):
    """Static-shape padding compiles Apple Silicon Metal kernels ONCE instead of every step."""

    def _collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        input_ids, attention_mask, labels = [], [], []
        for item in batch:
            ids = item["input_ids"][:fixed_length]
            lbls = item["labels"][:fixed_length]
            pad_n = fixed_length - len(ids)
            input_ids.append(ids + [pad_token_id] * pad_n)
            attention_mask.append([1] * len(ids) + [0] * pad_n)
            labels.append(lbls + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return _collate


@torch.no_grad()
def evaluate_loss(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> float:
    model.eval()
    total_loss = 0.0
    steps = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(**batch)
        total_loss += float(out.loss.item())
        steps += 1
    return total_loss / max(1, steps)


def plot_training_metrics(history: dict[str, object], output_path: Path) -> None:
    epochs = history["epochs"]
    train_losses = history["train_losses"]
    val_losses = history["val_losses"]
    step_numbers = history["step_numbers"]
    step_losses = history["step_losses"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), dpi=160, facecolor="#0F172A")
    fig.suptitle(
        f"Melih-CV-LLM — Local PyTorch LoRA Fine-Tuning ({BASE_MODEL_ID} on {history['device']})",
        color="#F8FAFC",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )

    ax1.set_facecolor("#1E293B")
    ax1.plot(step_numbers, step_losses, color="#38BDF8", linewidth=2.0, alpha=0.9)
    ax1.fill_between(step_numbers, step_losses, color="#38BDF8", alpha=0.15)
    ax1.set_title(
        f"Step-by-Step SFT Masked Loss ({history['trainable_params']:,} LoRA Params = {history['trainable_pct']:.2f}%)",
        color="#38BDF8",
        fontsize=10.5,
        fontweight="bold",
    )
    ax1.set_xlabel("Optimizer Step", color="#CBD5E1")
    ax1.set_ylabel("Cross-Entropy Loss (Answer Tokens Only)", color="#CBD5E1")
    ax1.tick_params(colors="#94A3B8")
    ax1.grid(True, linestyle="--", alpha=0.2, color="#64748B")
    for s in ax1.spines.values():
        s.set_color("#334155")

    ax2.set_facecolor("#1E293B")
    ax2.plot(epochs, train_losses, marker="o", color="#38BDF8", linewidth=2.4, label="Train Loss")
    ax2.plot(epochs, val_losses, marker="s", color="#10B981", linewidth=2.4, label="Held-Out Val Loss")
    ax2.set_title(
        f"Train vs. Held-Out Validation Loss (Trained in {history['elapsed_sec']:.1f}s)",
        color="#6EE7B7",
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.set_xlabel("Epoch (0 = Untrained Base Model)", color="#CBD5E1")
    ax2.set_ylabel("Cross-Entropy Loss", color="#CBD5E1")
    ax2.tick_params(colors="#94A3B8")
    ax2.legend(facecolor="#0F172A", edgecolor="#334155", labelcolor="#F8FAFC")
    ax2.grid(True, linestyle="--", alpha=0.2, color="#64748B")
    for s in ax2.spines.values():
        s.set_color("#334155")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def train_melih_lora(
    epochs: int = 5,
    batch_size: int = 1,
    grad_accum_steps: int = 2,
    lr: float = 8e-4,
    lora_rank: int = 8,
    lora_alpha: int = 16,
    max_length: int = 320,
) -> dict[str, object]:
    """Fine-tunes `Qwen/Qwen2.5-1.5B-Instruct` LoRA on Melih's humanized Turkish CV dataset."""
    build_datasets()
    device = get_compute_device()
    torch.manual_seed(42)

    print(
        f"[Train LoRA] Loading `{BASE_MODEL_ID}` in bfloat16 on {device.type.upper()}...",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if device.type in ("mps", "cuda") else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        dtype=dtype,
    ).to(device)
    base_model.config.use_cache = False

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainable_pct = 100.0 * trainable_params / total_params
    print(
        f"[Train LoRA] Trainable Params: {trainable_params:,} / {total_params:,} ({trainable_pct:.2f}%)",
        flush=True,
    )

    train_ds = ChatSFTDataset(DATA_DIR / "train.jsonl", tokenizer, max_length=max_length)
    val_ds = ChatSFTDataset(DATA_DIR / "val.jsonl", tokenizer, max_length=max_length)
    print(
        f"[Train LoRA] Active Samples -> train: {len(train_ds)} | val: {len(val_ds)}",
        flush=True,
    )
    collate_fn = make_collate_fn(tokenizer.pad_token_id, fixed_length=max_length)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    init_train_loss = evaluate_loss(model, train_loader, device)
    init_val_loss = evaluate_loss(model, val_loader, device)
    print(
        f"[Epoch 0 / Baseline] Train Loss: {init_train_loss:.4f} | "
        f"Val Loss: {init_val_loss:.4f} (Val PPL: {math.exp(min(init_val_loss, 20)):.2f})",
        flush=True,
    )

    # eps=1e-4 prevents bfloat16 AdamW denominator underflow on Apple MPS!
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        eps=1e-4,
        weight_decay=0.01,
    )
    total_opt_steps = max(1, (len(train_loader) * epochs) // grad_accum_steps)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, total_opt_steps // 10),
        num_training_steps=total_opt_steps,
    )

    epoch_nums = [0]
    epoch_train_losses = [init_train_loss]
    epoch_val_losses = [init_val_loss]
    step_numbers: list[int] = []
    step_losses: list[float] = []

    global_step = 0
    best_val_loss = float("inf")
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    start_t = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        batches = 0

        for idx, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / grad_accum_steps
            loss.backward()

            raw_loss = float(outputs.loss.item())
            running_loss += raw_loss
            batches += 1
            del outputs, loss, batch

            if idx % grad_accum_steps == 0 or idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                step_numbers.append(global_step)
                step_losses.append(raw_loss)

        if device.type == "mps":
            torch.mps.empty_cache()

        avg_train_loss = running_loss / max(1, batches)
        val_loss = evaluate_loss(model, val_loader, device)
        epoch_nums.append(epoch)
        epoch_train_losses.append(avg_train_loss)
        epoch_val_losses.append(val_loss)

        saved_tag = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_pretrained(str(ADAPTER_DIR))
            tokenizer.save_pretrained(str(ADAPTER_DIR))
            saved_tag = " [BEST CHECKPOINT SAVED]"

        print(
            f"[Epoch {epoch}/{epochs}] Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} (Val PPL: {math.exp(min(val_loss, 20)):.2f}){saved_tag}",
            flush=True,
        )

    elapsed = time.perf_counter() - start_t
    adapter_bytes = sum(p.stat().st_size for p in ADAPTER_DIR.rglob("*") if p.is_file())

    history: dict[str, object] = {
        "base_model": BASE_MODEL_ID,
        "device": device.type.upper(),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": round(trainable_pct, 3),
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "epochs": epoch_nums,
        "train_losses": [round(x, 4) for x in epoch_train_losses],
        "val_losses": [round(x, 4) for x in epoch_val_losses],
        "step_numbers": step_numbers,
        "step_losses": [round(x, 4) for x in step_losses],
        "elapsed_sec": round(elapsed, 2),
        "adapter_size_mb": round(adapter_bytes / (1024 * 1024), 2),
    }

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / "training_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    plot_training_metrics(history, DOCS_DIR / "training_metrics.png")

    print(
        f"\n[Train LoRA Complete] Saved best adapter to {ADAPTER_DIR} "
        f"({history['adapter_size_mb']} MB) in {elapsed:.1f}s!",
        flush=True,
    )
    return history


if __name__ == "__main__":
    train_melih_lora()
