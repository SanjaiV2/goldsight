# Image applicative GOLDSIGHT (Python 3.12 + uv, dépendances figées par uv.lock)
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /uvx /usr/local/bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

# libgomp1 : runtime OpenMP requis par LightGBM sous Linux
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1) dépendances seules (couche mise en cache tant que uv.lock ne change pas)
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-install-project --no-dev

# 2) code du projet
COPY src ./src
RUN uv sync --frozen --no-dev

# Pas de serveur avant la phase 5 : par défaut on vérifie la connexion à la base.
CMD ["python", "-m", "goldsight.db"]
