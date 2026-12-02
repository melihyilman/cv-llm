"""
Local PyTorch PEFT LoRA Fine-Tuning Pipeline (`Qwen/Qwen3-4B`).

Features:
- Prompt loss masking (`-100`) so CrossEntropyLoss optimizes only assistant response tokens
- Static-shape batch collation for stable Apple Silicon (MPS) Metal kernel reuse
- Cosine LR schedule with warmup, gradient accumulation, and best validation checkpoint saving
- Exports `docs/training_history.json` and `docs/training_metrics.png`
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
import time
from typing import Any
from peft import LoraConfig, TaskType, get_peft_model
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizerBase,
    get_cosine_schedule_with_warmup,
)

from src.config import (
    DEFAULT_BASE_MODEL_ID,
    PATHS,
    LoRATrainingConfig,
    get_compute_device,
    get_torch_dtype,
)
from src.dataset import build_datasets


logger = logging.getLogger(__name__)

# Backward-compatible constants
ROOT_DIR = PATHS.root_dir
DATA_DIR = PATHS.data_dir
ADAPTER_DIR = PATHS.adapter_dir
DOCS_DIR = PATHS.docs_dir
BASE_MODEL_ID = DEFAULT_BASE_MODEL_ID


def _apply_chat_template(
    tokenizer: PreTrainedTokenizerBase,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool,
) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


class ChatSFTDataset(Dataset):
    """Tokenizes chat records and masks system/user prompt tokens with `-100`."""

    def __init__(
        self,
        jsonl_path: Path,
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 320,
    ) -> None:
        self.samples: list[dict[str, list[int]]] = []
        with jsonl_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                messages = record["messages"]

                prompt_text = _apply_chat_template(
                    tokenizer, messages[:-1], add_generation_prompt=True
                )
                full_text = _apply_chat_template(
                    tokenizer, messages, add_generation_prompt=False
                )

                prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
                full_ids = tokenizer.encode(full_text, add_special_tokens=False)[:max_length]

                prompt_len = min(len(prompt_ids), len(full_ids))
                labels = [-100] * prompt_len + full_ids[prompt_len:]

                if any(label != -100 for label in labels):
                    self.samples.append({"input_ids": full_ids, "labels": labels})

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


def make_collate_fn(pad_token_id: int, fixed_length: int = 320):
    """Static-length padding avoids Metal/MPS dynamic-shape recompilation overhead."""

    def _collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        input_ids: list[list[int]] = []
        attention_mask: list[list[int]] = []
        labels: list[list[int]] = []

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
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    steps = 0
    for batch in loader:
        moved = {key: tensor.to(device) for key, tensor in batch.items()}
        outputs = model(**moved)
        total_loss += float(outputs.loss.item())
        steps += 1
    return total_loss / max(1, steps)


def plot_training_metrics(history: dict[str, Any], output_path: Path) -> None:
    """Exports training and validation loss curves (lazy matplotlib import)."""
    import matplotlib.pyplot as plt

    epochs = history["epochs"]
    train_losses = history["train_losses"]
    val_losses = history["val_losses"]
    step_numbers = history["step_numbers"]
    step_losses = history["step_losses"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), dpi=160, facecolor="#0F172A")
    fig.suptitle(
        f"Melih-CV-LLM — Local PyTorch LoRA Fine-Tuning ({history['base_model']} on {history['device']})",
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
    for spine in ax1.spines.values():
        spine.set_color("#334155")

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
    for spine in ax2.spines.values():
        spine.set_color("#334155")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def train_melih_lora(
    config: LoRATrainingConfig | None = None,
    base_model_id: str = BASE_MODEL_ID,
    adapter_dir: Path = ADAPTER_DIR,
) -> dict[str, Any]:
    """Fine-tunes a PEFT LoRA adapter on Melih Yılman's Turkish CV dataset."""
    cfg = config or LoRATrainingConfig()
    build_datasets()
    device = get_compute_device()
    dtype = get_torch_dtype(device)
    torch.manual_seed(cfg.seed)

    logger.info("Loading %s (%s) on %s", base_model_id, dtype, device.type.upper())
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(base_model_id, dtype=dtype).to(device)
    base_model.config.use_cache = False

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.lora_rank,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.target_modules),
    )
    model = get_peft_model(base_model, lora_cfg)

    total_params = sum(param.numel() for param in model.parameters())
    trainable_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
    trainable_pct = 100.0 * trainable_params / total_params
    logger.info(
        "Trainable LoRA params: %s / %s (%.2f%%)",
        f"{trainable_params:,}",
        f"{total_params:,}",
        trainable_pct,
    )

    train_ds = ChatSFTDataset(PATHS.train_dataset, tokenizer, max_length=cfg.max_length)
    val_ds = ChatSFTDataset(PATHS.val_dataset, tokenizer, max_length=cfg.max_length)
    collate_fn = make_collate_fn(int(tokenizer.pad_token_id), fixed_length=cfg.max_length)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate_fn)

    init_train_loss = evaluate_loss(model, train_loader, device)
    init_val_loss = evaluate_loss(model, val_loader, device)
    logger.info(
        "[Epoch 0] Train Loss=%.4f | Val Loss=%.4f (PPL=%.2f)",
        init_train_loss,
        init_val_loss,
        math.exp(min(init_val_loss, 20.0)),
    )

    trainable_tensors = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_tensors,
        lr=cfg.learning_rate,
        eps=cfg.adam_eps,
        weight_decay=cfg.weight_decay,
    )
    total_opt_steps = max(1, (len(train_loader) * cfg.epochs) // cfg.grad_accum_steps)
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
    adapter_dir.mkdir(parents=True, exist_ok=True)
    start_t = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        batches = 0

        for idx, batch in enumerate(train_loader, start=1):
            moved = {key: tensor.to(device) for key, tensor in batch.items()}
            outputs = model(**moved)
            loss = outputs.loss / cfg.grad_accum_steps
            loss.backward()

            raw_loss = float(outputs.loss.item())
            running_loss += raw_loss
            batches += 1
            del outputs, loss, moved

            if idx % cfg.grad_accum_steps == 0 or idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(trainable_tensors, max_norm=cfg.max_grad_norm)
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
            model.save_pretrained(str(adapter_dir))
            tokenizer.save_pretrained(str(adapter_dir))
            saved_tag = " [BEST CHECKPOINT SAVED]"

        logger.info(
            "[Epoch %d/%d] Train Loss=%.4f | Val Loss=%.4f (PPL=%.2f)%s",
            epoch,
            cfg.epochs,
            avg_train_loss,
            val_loss,
            math.exp(min(val_loss, 20.0)),
            saved_tag,
        )

    elapsed = time.perf_counter() - start_t
    adapter_bytes = sum(path.stat().st_size for path in adapter_dir.rglob("*") if path.is_file())

    history: dict[str, Any] = {
        "base_model": base_model_id,
        "device": device.type.upper(),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": round(trainable_pct, 3),
        "lora_rank": cfg.lora_rank,
        "lora_alpha": cfg.lora_alpha,
        "epochs": epoch_nums,
        "train_losses": [round(val, 4) for val in epoch_train_losses],
        "val_losses": [round(val, 4) for val in epoch_val_losses],
        "step_numbers": step_numbers,
        "step_losses": [round(val, 4) for val in step_losses],
        "elapsed_sec": round(elapsed, 2),
        "adapter_size_mb": round(adapter_bytes / (1024 * 1024), 2),
    }

    PATHS.docs_dir.mkdir(parents=True, exist_ok=True)
    PATHS.training_history.write_text(json.dumps(history, indent=2), encoding="utf-8")
    plot_training_metrics(history, PATHS.docs_dir / "training_metrics.png")

    logger.info(
        "Training complete — saved adapter to %s (%.2f MB) in %.1fs",
        adapter_dir,
        history["adapter_size_mb"],
        elapsed,
    )
    return history


def _parse_args() -> argparse.Namespace:
    defaults = LoRATrainingConfig()
    parser = argparse.ArgumentParser(description="Fine-tune a local PEFT LoRA adapter.")
    parser.add_argument("--model-id", default=BASE_MODEL_ID, help="Hugging Face base model ID.")
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--lr", type=float, default=defaults.learning_rate)
    parser.add_argument("--rank", type=int, default=defaults.lora_rank)
    parser.add_argument("--max-length", type=int, default=defaults.max_length)
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    args = _parse_args()
    train_config = LoRATrainingConfig(
        epochs=args.epochs,
        learning_rate=args.lr,
        lora_rank=args.rank,
        lora_alpha=args.rank * 2,
        max_length=args.max_length,
    )
    train_melih_lora(config=train_config, base_model_id=args.model_id)
