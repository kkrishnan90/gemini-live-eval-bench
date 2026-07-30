"""IAP auth middleware stub: enforced when enabled, open otherwise."""

import httpx
from api import IAP_EMAIL_HEADER, create_app


def _client(app) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


async def test_iap_enabled_requires_identity_header(store):
    app = create_app(store=store, enable_iap=True)
    async with _client(app) as client:
        assert (await client.get("/runs")).status_code == 401
        ok = await client.get("/runs", headers={IAP_EMAIL_HEADER: "accounts.google.com:a@b.co"})
        assert ok.status_code == 200
        # /health stays reachable for probes
        assert (await client.get("/health")).status_code == 200
        assert (await client.get("/openapi.json")).status_code == 200


async def test_iap_disabled_is_open(store):
    app = create_app(store=store, enable_iap=False)
    async with _client(app) as client:
        assert (await client.get("/runs")).status_code == 200


async def test_iap_env_toggle(store, monkeypatch):
    monkeypatch.setenv("ENABLE_IAP", "1")
    app = create_app(store=store)
    async with _client(app) as client:
        assert (await client.get("/runs")).status_code == 401


async def test_health_and_openapi(client, seeded):
    assert (await client.get("/health")).json() == {"status": "ok", "run": None}
    run_health = (await client.get("/health?run_id=run-api")).json()["run"]
    assert run_health["states"]["scored"] == 36
    assert run_health["rerun_rate"] == 0.0
    # OpenAPI is served with every router mounted
    paths = (await client.get("/openapi.json")).json()["paths"]
    assert "/runs/{run_id}/results" in paths
    assert "/scenarios/{scenario_id}/review" in paths
