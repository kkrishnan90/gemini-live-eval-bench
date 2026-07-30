# Live Eval Bench — api service (FastAPI + uvicorn).
# Build from the REPO ROOT (uv workspace context):
#   docker build -f services/api/Dockerfile -t gemini-live-eval-api .
# syntax=docker/dockerfile:1

FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# The uv workspace needs every member's pyproject to resolve; copy the whole
# workspace (libs + services + lockfile) — artifacts/, datasets/ etc. stay out.
COPY pyproject.toml uv.lock ./
COPY libs/ libs/
# services/ copied member-by-member: services/judge-pipeline exists as an
# EMPTY directory in the repo (deferred Phase-12 followup) and an empty dir
# matching the `services/*` workspace glob makes `uv sync` fail.
COPY services/api/ services/api/
COPY services/orchestrator/ services/orchestrator/
COPY services/trial-worker/ services/trial-worker/
COPY services/scenario-gen/ services/scenario-gen/
# --all-packages (not --package): trial_worker.worker imports eval_mocks which
# services/trial-worker/pyproject.toml does not declare yet (Phase-12 followup
# for the service team); installing every workspace member sidesteps the gap.
RUN uv sync --frozen --no-dev --all-packages

FROM python:3.12-slim-bookworm AS runtime
RUN groupadd --system app && useradd --system --gid app --create-home --home-dir /home/app app
WORKDIR /app
COPY --from=builder --chown=app:app /app /app
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PORT=8080
USER app
EXPOSE 8080
# Cloud Run injects PORT; create_app() reads DATABASE_URL / ENABLE_IAP from env.
CMD exec uvicorn --factory api.app:create_app --host 0.0.0.0 --port ${PORT}
