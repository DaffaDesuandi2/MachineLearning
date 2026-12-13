FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    USE_MOCK_MODEL=false \
    MODEL_ARTIFACTS_DIR=/app/model_artifacts \
    MODEL_PATH=/app/model_artifacts/mindcare_xgboost_pipeline.joblib \
    METADATA_PATH=/app/model_artifacts/metadata.json \
    PORT=8000

WORKDIR /app

COPY backend/requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY backend/app ./app
COPY backend/tests ./tests
COPY ml/model_artifacts ./model_artifacts

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]