#!/usr/bin/env python3
"""Hello-Gemini ADC check for the Live Eval Bench.

Verifies that Application Default Credentials can reach Vertex AI in the
target project/region by making one generate_content call to a Gemini flash
text model. Prints the authenticated principal and the model response.

Usage:
    GOOGLE_CLOUD_PROJECT=account-pocs GOOGLE_CLOUD_LOCATION=us-central1 \
        python scripts/check_vertex_access.py

Exits nonzero with a clear message on permission/auth failure.
"""

from __future__ import annotations

import os
import sys
from typing import NoReturn

MODEL = os.environ.get("CHECK_MODEL", "gemini-3.5-flash")


def fail(msg: str, code: int = 1) -> NoReturn:
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(code)


def authenticated_principal() -> str:
    """Best-effort: report who ADC says we are."""
    try:
        import google.auth  # bundled with google-genai's deps

        creds, _ = google.auth.default()
        # Refresh so service_account_email / token info is populated.
        try:
            import google.auth.transport.requests

            creds.refresh(google.auth.transport.requests.Request())
        except Exception:
            pass
        for attr in ("service_account_email", "signer_email", "_service_account_email"):
            email = getattr(creds, attr, None)
            if email and email != "default":
                return email
        # User creds (gcloud auth application-default login) don't expose the
        # email without an extra tokeninfo call; try it, but don't insist.
        token = getattr(creds, "token", None)
        if token:
            try:
                import json
                import urllib.request

                with urllib.request.urlopen(
                    "https://oauth2.googleapis.com/tokeninfo?access_token=" + token,
                    timeout=10,
                ) as resp:
                    info = json.load(resp)
                return info.get("email", "<user credentials, email not disclosed>")
            except Exception:
                pass
        return f"<{type(creds).__name__}>"
    except Exception as exc:  # pragma: no cover
        return f"<unable to determine principal: {exc}>"


def main() -> None:
    try:
        from google import genai
    except ImportError:
        fail(
            "The 'google-genai' package is not installed. "
            "Install project dependencies (e.g. `pip install google-genai` "
            "or `uv sync`) and retry."
        )

    project = os.environ.get("GOOGLE_CLOUD_PROJECT")
    location = os.environ.get("GOOGLE_CLOUD_LOCATION")
    if not project or not location:
        fail(
            "Set GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION, e.g.\n"
            "  GOOGLE_CLOUD_PROJECT=account-pocs GOOGLE_CLOUD_LOCATION=us-central1 "
            "python scripts/check_vertex_access.py"
        )

    principal = authenticated_principal()
    print(f"Project:   {project}")
    print(f"Location:  {location}")
    print(f"Principal: {principal}")
    print(f"Model:     {MODEL}")

    try:
        client = genai.Client(vertexai=True, project=project, location=location)
        response = client.models.generate_content(
            model=MODEL,
            contents="Reply with exactly: Live Eval Bench Vertex access OK.",
        )
    except Exception as exc:
        msg = str(exc)
        hint = ""
        if "403" in msg or "PERMISSION_DENIED" in msg:
            hint = (
                f"\nHint: the principal above lacks roles/aiplatform.user on "
                f"project '{project}', or the aiplatform API is not enabled."
            )
        elif "401" in msg or "UNAUTHENTICATED" in msg or "default credentials" in msg.lower():
            hint = (
                "\nHint: no valid ADC found. Run `gcloud auth login` and "
                "`gcloud auth application-default login` with an identity "
                f"that can access '{project}'."
            )
        fail(f"Vertex AI generate_content call failed: {exc}{hint}")

    text = getattr(response, "text", None) or "<no text in response>"
    print(f"\nResponse:  {text.strip()}")
    print("\nVertex AI access check PASSED.")


if __name__ == "__main__":
    main()
