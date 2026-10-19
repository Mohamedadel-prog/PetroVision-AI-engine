# PetroVision 360 - AI engine
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models/hf \
    YOLO_CONFIG_DIR=/models/ultralytics

WORKDIR /app

# Runtime library needed by OpenCV (headless build)
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# CPU build of PyTorch by default (~200 MB instead of ~2.5 GB for the CUDA build).
# GPU build (needs the NVIDIA container toolkit):
#   docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu118 -t petrovision .
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install torch torchvision --index-url ${TORCH_INDEX} \
    && pip install -r requirements.txt

# Project files (see .dockerignore: no venv, videos, weights or secrets)
COPY . .

# Run as a normal user; /models holds the HuggingFace + Ultralytics caches
RUN useradd -m app && mkdir -p /models /app/temp_videos && chown -R app:app /app /models
USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]