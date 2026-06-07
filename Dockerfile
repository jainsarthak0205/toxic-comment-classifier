# syntax=docker/dockerfile:1.6
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TOXIC_MODEL_PATH=/data/toxic.pkl

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
 && pip install --no-cache-dir "fastapi>=0.110" "uvicorn[standard]>=0.27"

COPY toxic_classifier ./toxic_classifier
COPY README.md LICENSE pyproject.toml ./

# Train on the bundled corpus at image-build time so the container starts ready.
# Remove this step if you'd rather train at runtime via POST /train.
RUN mkdir -p /data \
 && python -m toxic_classifier train --out /data/toxic.pkl --seed 0

EXPOSE 8000

CMD ["uvicorn", "toxic_classifier.api:app", "--host", "0.0.0.0", "--port", "8000"]
