# Live Eval Bench — scenario-gen (Cloud Run Job, spec §6 pipeline).
# Build from the REPO ROOT (uv workspace context):
#   docker build -f services/scenario-gen/Dockerfile -t gemini-live-eval-scenario-gen .
# Run:  docker run IMAGE --input contract.json --out /out --n 5
# syntax=docker/dockerfile:1

FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY libs/ libs/
# Member-by-member: the empty services/judge-pipeline dir would break the
# `services/*` workspace glob (see services/api/Dockerfile).
COPY services/api/ services/api/
COPY services/orchestrator/ services/orchestrator/
COPY services/trial-worker/ services/trial-worker/
COPY services/scenario-gen/ services/scenario-gen/
RUN uv sync --frozen --no-dev --package scenario-gen

FROM python:3.12-slim-bookworm AS runtime
RUN groupadd --system app && useradd --system --gid app --create-home --home-dir /home/app app
WORKDIR /app
COPY --from=builder --chown=app:app /app /app
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1
USER app
# Job, not a service: no PORT. Args come from the Cloud Run Job execution
# override (see infra/cloudrun.tf) and are appended to this entrypoint.
ENTRYPOINT ["python", "-m", "scenario_gen"]
CMD ["--help"]
