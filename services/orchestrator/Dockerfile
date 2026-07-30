# Live Eval Bench — orchestrator (Pub/Sub trial consumer loop; the trial
# worker runs IN-PROCESS inside this consumer — see infra/README.md).
# Build from the REPO ROOT (uv workspace context):
#   docker build -f services/orchestrator/Dockerfile -t gemini-live-eval-orchestrator .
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
COPY datasets/noise/ datasets/noise/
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
# PHASE-12 FOLLOWUP (source change owned by the service team):
# orchestrator has no module entrypoint yet — TrialConsumer.consume() is
# library API only. Add services/orchestrator/src/orchestrator/__main__.py:
#
#   raise SystemExit(__import__("asyncio").run(serve()))
#
# where serve() wires OrchestratorSettings -> TrialStore/Governor ->
# TrialConsumer(default_trial_runner(...), default_gate_runner(...)).consume()
# plus a minimal $PORT health listener (Cloud Run requires one even with
# cpu_idle = false). Until that lands, this image is intentionally NOT
# enabled in Terraform (infra: var.enable_services defaults to false).
CMD ["python", "-m", "orchestrator"]
