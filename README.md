---
title: Melih Yilman AI CV Twin
emoji: 🧠
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.23.0
app_file: app.py
pinned: false
---

# Melih-CV-LLM — First-Person AI CV Digital Twin (`Qwen3-4B` · Hybrid RAG · Guardrails · RAFT-LoRA)

[![Live Demo on Hugging Face](https://img.shields.io/badge/🤗%20Live%20Demo-Hugging%20Face%20Spaces-blue)](https://huggingface.co/spaces/melihyilman/cv-llm)
[![CI](https://github.com/melihyilman/cv-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/melihyilman/cv-llm/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-MPS%20%7C%20CUDA%20%7C%20CPU-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-SSE%20Streaming-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Interactive First-Person Turkish AI Portfolio Agent for [Melih Yılman](mailto:melihyilman@gmail.com)** — Senior Software Engineer · Applied AI Engineer · Forward Deployed Engineer (9 years of production enterprise & digital banking experience).
>
> **Zero Ollama. Zero Paid APIs.** Built from first principles in pure PyTorch with **Hybrid RAG** (Dense PyTorch Cosine Similarity + Okapi BM25 + Reciprocal Rank Fusion), **3-Layer Production Guardrails** (Prompt Injection + Deterministic Compensation Policy + Inference-Time `-inf` `LogitsProcessor`), **Live Token-by-Token Streaming**, a **Local PyTorch RAFT-LoRA Fine-Tuning Pipeline**, and an **Automated Evaluation Harness**.

### 💬 Try It Live — Click the Chat Window Below!

[![Melih Yılman AI CV Chat — Launch Live Demo](docs/chat_preview.svg)](https://huggingface.co/spaces/melihyilman/cv-llm)

---

## Why I Built This (Instead of a Generic ChatGPT API Wrapper)

Most AI portfolio projects wrap a third-party chat API in 30 lines of boilerplate. This repository demonstrates end-to-end **Applied AI & Forward Deployed Engineering** across the full lifecycle:

1. **Pure-PyTorch Hybrid RAG (`src/cv_index.py`)**: Indexes my CV ([data/melih_cv_tr.md](data/melih_cv_tr.md) & [data/Melih_Yilman_CV.pdf](data/Melih_Yilman_CV.pdf)) with L2-normalized PyTorch dense embeddings (handling Turkish agglutinative morphology) fused with Okapi BM25 via **Reciprocal Rank Fusion (`k=60`)**. Always pins core profile context alongside Top-3 retrieved chunks to prevent retrieval blind spots on general interview questions.
2. **3-Layer Production Guardrails (`src/guardrails.py`)**:
   - **Layer 1 — Input Guardrail**: Blocks Turkish & English Prompt Injection / jailbreak attempts before consuming GPU compute.
   - **Layer 2 — Compensation Policy Guardrail**: Deterministically intercepts salary/compensation queries (*"Kaç para istiyon?"*, *"Maaş beklentin nedir?"*) and directs recruiters to `melihyilman@gmail.com` with **0% hallucination risk**.
   - **Layer 3 — Inference-Time `-inf` `LogitsProcessor`**: Boundary-safe constrained decoding across Qwen's 151K BPE vocabulary that overwrites banned token logits to `-inf` right before `softmax` (mathematically `0.0%` probability).
3. **Local PyTorch Inference & Live Streaming (`src/agent.py`, `src/api.py`, `app.py`)**:
   - Powered by **`Qwen/Qwen3-4B`** in non-thinking mode (`enable_thinking=False`) with live token-by-token streaming via `TextIteratorStreamer` (FastAPI SSE `/api/chat/stream` + Gradio `yield` for **Hugging Face Spaces ZeroGPU Free**).
   - Includes a live **Model Mode Toggle** comparing the grounded Melih AI Twin vs. ungrounded Base Model.
4. **Reproducible PyTorch RAFT-LoRA Fine-Tuning (`src/dataset.py`, `src/train_lora.py`)**:
   - Full local Apple Silicon (`MPS`) / CUDA LoRA training script with **`-100` Prompt Loss Masking**, cosine LR warmup, held-out validation tracking, and best-checkpoint saving.
5. **Automated Evaluation Harness (`src/eval.py`)**:
   - Benchmarks Retrieval (`Recall@1`, `Recall@3`, `MRR`), Before-vs-After Fact Accuracy, and Guardrail Pass Rate, generating [docs/eval_report.md](docs/eval_report.md) and visual charts automatically.

---

## System Architecture

```mermaid
flowchart LR
    Q["Recruiter Question (TR)"] --> IG["1. Input & Policy Guardrails\n(Prompt Injection + Salary Policy)"]
    IG --> RAG["2. Hybrid RAG (PyTorch + BM25 + RRF)\nPinned Profile + Top-3 CV Chunks"]
    RAG --> LLM["3. Qwen3-4B (+ Optional LoRA)\nLocal MPS / HF ZeroGPU Free"]
    LLM --> LP["4. -inf LogitsProcessor\n(Boundary-Safe Hard Ban)"]
    LP --> STREAM["5. Live Token-by-Token Stream\n(FastAPI SSE + Gradio UI + Citations)"]
```

---

## Automated Benchmarks & Training Experiments

| Benchmark | Result |
| :--- | ---: |
| **Untrained Base Model (No RAG / No LoRA)** — Held-Out CV Fact Accuracy | `4.2%` |
| **Self-Trained `RAFT-LoRA` + Hybrid RAG** — Held-Out CV Fact Accuracy | **`72.2%` (17× improvement)** |
| **Hybrid RAG Retrieval** — `Recall@1` / `Recall@3` / `MRR` | **`87.5%` / `87.5%` / `0.875`** |
| **Safety Guardrails** — Prompt Injection + Salary Policy + `-inf` Logit Masking | **`100.0%`** |
| **LoRA Validation Perplexity** — Epoch 0 Baseline → Epoch 5 | **`9.54` → `4.98`** |

![RAFT-LoRA Training & Validation Convergence](docs/training_metrics.png)

![Before vs After Evaluation Benchmark](docs/eval_comparison.png)

*(Full per-question benchmark report in [docs/eval_report.md](docs/eval_report.md).)*

---

## Quickstart (Run Locally)

```bash
# 1. Create virtual environment and install dependencies
make setup

# 2. Run automated unit & API tests
make test

# 3. Launch the interactive FastAPI Streaming Web App on http://127.0.0.1:7860
make serve

# 4. (Optional) Run local PyTorch RAFT-LoRA fine-tuning & evaluation benchmarks
make train
make eval
```

---

## Free Cloud Deployment (Hugging Face Spaces — $0/month)

Configured out-of-the-box for **Hugging Face Spaces (`Gradio` SDK + `ZeroGPU Free`)**:
- `app.py` binds GPU dynamically inside `@spaces.GPU(duration=90)` (zero CUDA allocation at import time).
- `requirements.txt` and `README.md` YAML metadata are pre-configured for 1-push deployment:

```bash
git remote add hf https://huggingface.co/spaces/melihyilman/cv-llm
git push --force hf main
```

---

## Repository Structure

```text
├── app.py                      # Hugging Face Spaces Free Gradio + ZeroGPU entrypoint
├── src/
│   ├── cv_index.py             # Pure-PyTorch Dense + Okapi BM25 + RRF Hybrid RAG
│   ├── guardrails.py           # Prompt Injection, Salary Policy & -inf LogitsProcessor
│   ├── agent.py                # Qwen3-4B / LoRA inference & TextIteratorStreamer engine
│   ├── api.py                  # FastAPI REST & SSE streaming backend (/api/chat/stream)
│   ├── dataset.py              # Reproducible humanized Turkish SFT/RAFT dataset builder
│   ├── train_lora.py           # Local PyTorch RAFT-LoRA trainer (-100 loss masking)
│   └── eval.py                 # Automated evaluation harness & chart generator
├── web/index.html              # Dark-mode streaming Chat UI + Live RAG & Trace Inspector
├── data/
│   ├── Melih_Yilman_CV.pdf     # Source CV PDF
│   ├── melih_cv_tr.md          # Humanized Turkish knowledge base
│   ├── melih_persona_notes.md  # FDE & Applied AI positioning notes
│   ├── train.jsonl             # Curated Turkish SFT training split
│   └── eval_benchmark.jsonl    # Held-out evaluation benchmark
├── docs/                       # Training loss curves & automated eval reports
├── tests/test_cv_agent.py      # Fast CI unit & FastAPI integration tests
├── .github/workflows/ci.yml    # GitHub Actions automated pytest CI
├── Dockerfile                  # Optional containerized deployment
├── Makefile                    # Developer workflow commands
├── requirements.txt            # Hugging Face Spaces dependencies
└── LICENSE                     # MIT License
```

---

## Contact

**Melih Yılman** — Istanbul, Türkiye
- **Email:** `melihyilman@gmail.com`
- **Phone:** `+90 545 120 0294`
