"""IAP-ready authentication middleware — Phase 9 STUB.

Behind Identity-Aware Proxy, every proxied request carries
``x-goog-authenticated-user-email`` (and a signed
``x-goog-iap-jwt-assertion``). This stub enforces only the presence of the
email header when ``ENABLE_IAP=1`` (or the app factory enables it), and
stashes the caller identity on the request scope; with IAP disabled the API
is open (local dev).

Phase 12 hardens this into real JWT-assertion verification against Google's
public keys + audience check — the middleware seam is already in place.
Pure-ASGI so it costs nothing per request; WebSocket scopes are passed
through (IAP terminates WS auth at the proxy itself).
"""

from __future__ import annotations

import json
from typing import Any

from starlette.datastructures import Headers

__all__ = ["IAP_EMAIL_HEADER", "IapAuthMiddleware"]

IAP_EMAIL_HEADER = "x-goog-authenticated-user-email"
#: paths that stay reachable without identity (probes, schema, docs UI).
EXEMPT_PATHS = frozenset({"/health", "/openapi.json", "/docs", "/redoc"})


class IapAuthMiddleware:
    def __init__(self, app: Any, *, enabled: bool) -> None:
        self.app = app
        self.enabled = enabled

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if not self.enabled or scope["type"] != "http" or scope["path"] in EXEMPT_PATHS:
            await self.app(scope, receive, send)
            return
        email = Headers(scope=scope).get(IAP_EMAIL_HEADER)
        if not email:
            body = json.dumps({"detail": "IAP identity header missing"}).encode()
            await send(
                {
                    "type": "http.response.start",
                    "status": 401,
                    "headers": [(b"content-type", b"application/json")],
                }
            )
            await send({"type": "http.response.body", "body": body})
            return
        scope.setdefault("state", {})["iap_email"] = email
        await self.app(scope, receive, send)
