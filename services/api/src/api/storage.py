"""Artifact link resolution for the drill-down (§14 screen 6).

Local/dev modes have no signer, so the "signed-URL-style" contract is an
interface: :class:`StorageLinker.link` maps a stored artifact reference
(local path or ``gs://bucket/object``) to something the browser can fetch.

- :class:`LocalStorageLinker` — returns ``file://`` URLs for filesystem
  paths (the shape the live runner writes under ``artifacts/``).
- :class:`FakeGcsLinker` — returns fake-gcs-server media URLs
  (``…/storage/v1/b/<bucket>/o/<object>?alt=media``, compose port 4443).
- :class:`GcsStorageLinker` — returns short-lived V4 URLs signed through IAM
  by the Cloud Run API service account.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any, Protocol
from urllib.parse import quote

__all__ = ["FakeGcsLinker", "GcsStorageLinker", "LocalStorageLinker", "StorageLinker"]


class StorageLinker(Protocol):
    def link(self, ref: str) -> str:
        """Resolve one stored artifact reference to a fetchable URL."""
        ...


class LocalStorageLinker:
    """Filesystem passthrough: absolute/relative paths become file:// URLs."""

    def __init__(self, base_dir: str | None = None) -> None:
        self.base_dir = base_dir.rstrip("/") if base_dir else None

    def link(self, ref: str) -> str:
        if ref.startswith(("http://", "https://", "file://")):
            return ref
        path = ref
        if self.base_dir and not path.startswith("/"):
            path = f"{self.base_dir}/{path}"
        return f"file://{path}" if path.startswith("/") else path


class FakeGcsLinker:
    """fake-gcs-server media links for the compose stack (port 4443)."""

    def __init__(self, bucket: str, endpoint: str = "http://localhost:4443") -> None:
        self.bucket = bucket
        self.endpoint = endpoint.rstrip("/")

    def link(self, ref: str) -> str:
        obj = ref
        if obj.startswith("gs://"):
            without = obj[len("gs://") :]
            bucket, _, obj = without.partition("/")
        else:
            bucket = self.bucket
        return f"{self.endpoint}/storage/v1/b/{bucket}/o/{quote(obj, safe='')}?alt=media"


class GcsStorageLinker:
    """Short-lived V4 URLs signed through IAM by the Cloud Run service account."""

    def __init__(self, bucket: str, expiry: timedelta = timedelta(minutes=15)) -> None:
        import google.auth
        from google.auth import iam
        from google.auth.transport.requests import Request
        from google.cloud import storage
        from google.oauth2 import service_account

        credentials, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        request = Request()
        credentials.refresh(request)
        email = getattr(credentials, "service_account_email", None)
        if not email:
            raise RuntimeError("default credentials do not expose a service-account email")
        signer = iam.Signer(request, credentials, email)
        self._credentials = service_account.Credentials(
            signer=signer,
            service_account_email=email,
            token_uri="https://oauth2.googleapis.com/token",
        )
        self._bucket = storage.Client(credentials=credentials).bucket(bucket)
        self._expiry = expiry

    def link(self, ref: str) -> str:
        without = ref[len("gs://") :] if ref.startswith("gs://") else ref
        bucket, sep, obj = without.partition("/")
        blob = (self._bucket if not sep else self._bucket.client.bucket(bucket)).blob(
            obj if sep else bucket
        )
        return blob.generate_signed_url(
            version="v4",
            expiration=self._expiry,
            method="GET",
            credentials=self._credentials,
        )


def link_artifacts(linker: StorageLinker, artifacts: dict[str, Any] | None) -> dict[str, str]:
    """Resolve every string-valued artifact reference on a trial row."""
    if not artifacts:
        return {}
    return {name: linker.link(ref) for name, ref in artifacts.items() if isinstance(ref, str)}
