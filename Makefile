COMPOSE ?= docker compose

.PHONY: dev dev-down dev-logs test test-integration lint fmt verify-release-ready realism-gate

dev: ## Start local dev stack (postgres, gcs, pubsub) and wait for health
	$(COMPOSE) up -d
	./scripts/dev/wait_healthy.sh
	PUBSUB_EMULATOR_HOST=localhost:8085 GOOGLE_CLOUD_PROJECT=account-pocs uv run --with google-cloud-pubsub python scripts/dev/bootstrap_pubsub.py

dev-down: ## Stop local dev stack
	$(COMPOSE) down

dev-logs: ## Tail local dev stack logs
	$(COMPOSE) logs -f

test: ## Run unit tests (excludes integration)
	uv run pytest -m "not integration"

test-integration: ## Run integration tests (requires dev stack / GCP access)
	uv run pytest -m integration

lint: ## Ruff lint
	uvx ruff check .

fmt: ## Ruff format
	uvx ruff format .

verify-release-ready: ## Verify immutable source identity and all release quality gates
	uv run python scripts/verify_release_ready.py

realism-gate: ## Run realism KPI gate over tracked fixture bundles (exits 1 on real failures)
	uv run python scripts/realism_kpis.py \
	  tests/fixtures/gate-bundles/live-trial-1 \
	  tests/fixtures/gate-bundles/live-trial-2 \
	  tests/fixtures/gate-bundles/live-trial-5 \
	  tests/fixtures/gate-bundles/live-pert-combined \
	  --gate scored --baseline-allow legacy --json > /tmp/kpis.json
