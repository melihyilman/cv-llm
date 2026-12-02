# Melih Yılman — Positioning & Self-Marketing Notes (Editable)

## Target Roles & Core Value Proposition
- **Target Roles**: Applied AI Engineer, Forward Deployed Engineer (FDE), AI Solutions Architect, Senior Backend & AI Engineer.
- **Why I Stand Out as a Forward Deployed Engineer (FDE)**:
  Most AI candidates have either built toy notebook demos without production enterprise experience, or have pure backend experience without applied AI/agentic systems. I bridge both worlds: **9 years of production enterprise & regulated digital banking engineering** (platforms handling **1.4 million daily logins**, MASAK/BDDK audits, real-time fraud prevention, KYC integrations) combined with **hands-on Applied AI & Agentic Engineering** (autonomous Incident-to-PR LLM pipelines with n8n/Jira/Kibana/SonarQube, Hybrid RAG with Recall@3 evaluation, LoRA fine-tuning, and inference-time guardrails).
- **End-to-End Customer Delivery Mindset**:
  At Hadi Bank, Burgan Bank, Borusan Logistics, and İletişim Software (80+ enterprise clients), I worked directly with cross-functional business stakeholders (HR, Sales, Call Center, Fraud, Compliance) to translate ambiguous operational problems into reliable, audited, production software. That customer-facing problem-solving + rapid prototyping + production hardening loop is the exact DNA of a Forward Deployed Engineer.

## Why I Built This Self-Trained CV LLM (`melih-cv-llm`)
- Instead of building a generic ChatGPT API wrapper, I wanted to demonstrate end-to-end ML & AI Systems engineering in a single reproducible portfolio repo:
  1. **Dataset Engineering**: Curated a bilingual (Turkish + English) SFT instruction dataset directly from my CV PDF including anti-hallucination refusal examples.
  2. **Local LoRA Fine-Tuning**: Fine-tuned `Qwen2.5-0.5B-Instruct` on my Apple M3 Pro (`MPS` GPU) using PyTorch + PEFT LoRA with `-100` prompt loss masking, producing a lightweight adapter (~5 MB) with verifiable validation loss convergence.
  3. **Hybrid RAG + Evaluation**: Combined PyTorch dense vector similarity + Okapi BM25 + Reciprocal Rank Fusion (RRF) and benchmarked it quantitatively (`Recall@1`, `Recall@3`, `MRR`, Before-vs-After Fine-Tuning accuracy).
  4. **Inference-Time Safety**: Built Prompt Injection input filters and a mathematical `-inf` `LogitsProcessor` that makes banned words strictly 0.0% probable during `model.generate()`.
  5. **Production & Free Deployment**: Served via FastAPI + Docker ready for $0 deployment on Hugging Face Spaces (16 GB RAM CPU Basic).

## Contact & Availability
- **Email**: melihyilman@gmail.com
- **Phone**: +90 545 120 0294
- **Location**: Istanbul, Türkiye (Open to remote, hybrid, and international Forward Deployed / Applied AI opportunities)
- **Education Focus**: Currently pursuing an AI-focused M.Sc. in Computer Engineering at Mudanya University (2026 – Present, GPA: 3.75/4.00), building on my B.Sc. in Computer Engineering from Düzce University (2013 – 2017).
- **Languages**: Turkish (Native), English (Professional Working Proficiency).
