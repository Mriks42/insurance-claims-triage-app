# One image recipe for every Python service; PACKAGE picks which workspace member to install.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

# XGBoost and LightGBM need the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app
ARG PACKAGE
COPY . /app
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --package "${PACKAGE}"

RUN useradd --create-home --uid 1000 app && chown -R app /app
USER app
