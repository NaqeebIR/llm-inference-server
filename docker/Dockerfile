# CPU image: runs anywhere (laptop, CI, Hugging Face Spaces). For GPUs use Dockerfile.gpu.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/models
WORKDIR /app

# CPU-only torch wheel keeps the image ~1 GB instead of ~5 GB.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY llmserve ./llmserve
RUN pip install ".[model]"

RUN useradd -m app && mkdir -p /models && chown app /models
USER app

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=120s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "llmserve.main:app", "--host", "0.0.0.0", "--port", "8000"]
