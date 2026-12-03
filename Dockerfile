# Robustness Studio: one CPU container serving the API, the native MuJoCo workers and the built web
# app. Build from the repository root: `docker build -t robustness-studio .`
# The Hugging Face Space build (deploy/huggingface/) runs the same steps on a pinned git commit.

FROM node:22-bookworm-slim AS web
WORKDIR /src/web
COPY web/package.json web/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/ ./
COPY assets/go1 /src/assets/go1
COPY policies /src/policies
COPY presets/m6-candidates-v1 /src/presets/m6-candidates-v1
RUN npm run build

FROM python:3.12-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.7.3 /uv /uvx /bin/
ENV UV_PYTHON_DOWNLOADS=never \
    UV_HTTP_TIMEOUT=300 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PYTHONUNBUFFERED=1
RUN useradd --create-home --uid 1000 app
WORKDIR /app
COPY --chown=app pyproject.toml uv.lock .python-version README.md LICENSE ./
RUN uv sync --frozen --no-dev --extra server --no-install-project
COPY --chown=app . .
RUN uv sync --frozen --no-dev --extra server && rm -rf web/node_modules web/dist
COPY --from=web --chown=app /src/web/dist web/dist
RUN chown app /app && /app/.venv/bin/robustlab verify-assets && /app/.venv/bin/robustlab doctor

ARG ROBUSTLAB_BUILD_REVISION
ARG RENDER_GIT_COMMIT
RUN revision="${ROBUSTLAB_BUILD_REVISION:-$RENDER_GIT_COMMIT}"; \
    if [ -n "$revision" ]; then printf '%s\n' "$revision" > DEPLOYED_COMMIT; fi

USER app
# Public-deployment defaults. Render Free overrides them in deploy/render/runtime.env.
ENV PORT=7860 \
    ROBUSTLAB_RUNS_DIR=/tmp/robustlab-runs \
    ROBUSTLAB_TRUST_PROXY=1 \
    ROBUSTLAB_HARDENING_WORKERS=2 \
    ROBUSTLAB_HARDENING_WALL_S=60 \
    ROBUSTLAB_DISCOVERY_TIMEOUT_S=120
EXPOSE 7860
CMD ["sh", "-c", "exec /app/.venv/bin/robustlab serve --host 0.0.0.0 --port ${PORT}"]
