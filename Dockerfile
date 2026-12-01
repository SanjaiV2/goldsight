# ---------------------------------------------------------------- 1) interface React
FROM node:22-alpine AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ---------------------------------------------------------------- 2) application Python
# Image applicative GOLDSIGHT (Python 3.12 + uv, dépendances figées par uv.lock)
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /uvx /usr/local/bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8000 \
    FRONTEND_DIST=/app/frontend/dist \
    RADAR_MODEL_PATH=/app/models_store/radar.joblib

# libgomp1 : runtime OpenMP requis par LightGBM sous Linux
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# dépendances seules (couche mise en cache tant que uv.lock ne change pas)
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-install-project --no-dev

# code du projet + interface construite
COPY src ./src
RUN uv sync --frozen --no-dev
COPY --from=frontend /frontend/dist ./frontend/dist

EXPOSE 8000
# Le modèle (models_store/radar.joblib) est monté en volume : voir docker-compose.yml.
CMD ["goldsight-radar"]
