# linux/amd64, 2 CPU / 4 GB, no GPU (CONTRACT.md section 3 rule 5).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /srv

# Dependencies first so the layer is cached across code changes.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY data/ ./data/

EXPOSE 8000

# Shell form so ${PORT} expands at runtime. The port is injected by the evaluator and
# must not be hardcoded: the validator deliberately runs the container on 8937.
CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1
