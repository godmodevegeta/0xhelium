# Hugging Face Space (Docker SDK) build: a clean clone of the public GitHub repository at a pinned
# commit, then the same steps as the repository's Dockerfile. To deploy another revision, change
# COMMIT (a full SHA that is already pushed to GitHub).
ARG COMMIT=REPLACE_WITH_COMMIT

FROM alpine/git:2.47.2 AS source
ARG COMMIT
RUN git clone --filter=blob:none https://github.com/godmodevegeta/0xhelium.git /src \
 && git -C /src checkout --detach "${COMMIT}" \
 && git -C /src log -1 --format='%H %cI' > /src/DEPLOYED_COMMIT \
 && rm -rf /src/.git

FROM node:22-bookworm-slim AS web
COPY --from=source /src/web /src/web
COPY --from=source /src/assets/go1 /src/assets/go1
COPY --from=source /src/policies /src/policies
COPY --from=source /src/presets/m6-candidates-v1 /src/presets/m6-candidates-v1
WORKDIR /src/web
RUN npm ci --no-audit --no-fund && npm run build

FROM python:3.12-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.7.3 /uv /uvx /bin/
ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PYTHONUNBUFFERED=1
RUN useradd --create-home --uid 1000 app
WORKDIR /app
COPY --from=source --chown=app /src/ /app/
RUN uv sync --frozen --no-dev --extra server && rm -rf web/node_modules web/dist
COPY --from=web --chown=app /src/web/dist /app/web/dist
RUN chown app /app && /app/.venv/bin/robustlab verify-assets && /app/.venv/bin/robustlab doctor && cat /app/DEPLOYED_COMMIT

USER app
ENV PORT=7860 \
    ROBUSTLAB_RUNS_DIR=/tmp/robustlab-runs \
    ROBUSTLAB_TRUST_PROXY=1 \
    ROBUSTLAB_HARDENING_WORKERS=2 \
    ROBUSTLAB_HARDENING_WALL_S=60 \
    ROBUSTLAB_DISCOVERY_TIMEOUT_S=120
EXPOSE 7860
CMD ["sh", "-c", "exec /app/.venv/bin/robustlab serve --host 0.0.0.0 --port ${PORT}"]
