FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PAD_SERVE_DEMO=1 \
    PAD_CORS_ORIGINS=http://127.0.0.1:8010,http://localhost:8010

RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY pad ./pad
COPY service ./service
COPY tools ./tools
COPY profiles ./profiles
COPY demo ./demo

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir ".[api]" \
    && useradd --create-home --shell /bin/bash paduser \
    && chown -R paduser:paduser /app

USER paduser
EXPOSE 8010

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8010/saglik', timeout=4)"

CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8010"]
