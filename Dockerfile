FROM node:24-alpine AS ui
WORKDIR /ui
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PORT=8080
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY resolveai.py .
COPY src/ src/
COPY configs/ configs/
COPY backend/ backend/
COPY artifacts/ artifacts/
COPY reports/*.json reports/
COPY data/models/ data/models/
COPY data/prepared/passages.json data/prepared/index_keys.json data/prepared/dense.faiss data/prepared/replay.json data/prepared/
COPY --from=ui /ui/dist frontend/dist
RUN useradd --system appuser && chown appuser /app/data
USER appuser
CMD ["sh","-c","exec python -m uvicorn backend.app:app --host 0.0.0.0 --port ${PORT} --workers 1"]
