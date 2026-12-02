# Production Dockerfile ready for $0 FREE deployment on Hugging Face Spaces (CPU Basic: 16 GB RAM)
FROM python:3.11-slim

WORKDIR /app

# Install CPU PyTorch wheel first (much smaller image than CUDA wheel!)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Install remaining lightweight ML & FastAPI dependencies
RUN pip install --no-cache-dir \
    transformers>=4.45.0 \
    peft>=0.13.0 \
    accelerate>=0.34.0 \
    safetensors>=0.4.5 \
    pypdf>=5.0.0 \
    fastapi>=0.115.0 \
    uvicorn>=0.30.0 \
    httpx>=0.27.0

# Copy application code, CV data, and trained LoRA adapter (~5 MB)
COPY data/ /app/data/
COPY adapters/ /app/adapters/
COPY docs/ /app/docs/
COPY src/ /app/src/
COPY web/ /app/web/

# Hugging Face Spaces requires caches inside writable /tmp and serving on port 7860
ENV HF_HOME=/tmp/hf_cache
ENV TRANSFORMERS_CACHE=/tmp/hf_cache
ENV TORCH_HOME=/tmp/torch_cache
ENV PORT=7860

EXPOSE 7860

CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-7860}"]
