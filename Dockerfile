# Reproducible environment: `docker build -t signal-sense .` then
#   docker run --rm -p 8000:8000 signal-sense                      # dashboard
#   docker run --rm -v "$PWD/results:/app/results" signal-sense bash run.sh experiments
FROM python:3.12-slim

# Runtime libraries the pip-installed SUMO 1.28 binaries link against (no GUI is ever started).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libx11-6 libxext6 libxrender1 libgl1 libxcb1 libexpat1 libatomic1 git \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --extra dev --no-install-project
COPY . .
RUN uv sync --frozen --extra dev

ENV PORT=8000 PATH="/app/.venv/bin:${PATH}"
EXPOSE 8000
CMD ["bash", "run.sh", "dashboard"]
