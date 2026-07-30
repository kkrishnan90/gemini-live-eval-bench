"""Shared base models.

Strict-but-pragmatic policy: all artifact models forbid extra fields so that
schema drift between services is caught at parse time. Event models
(``events.py``) are the deliberate exception — Phase 1/2 emitters may add
fields before the schemas catch up, so those stay permissive.
"""

from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    """Base for artifact models: extra fields are rejected."""

    model_config = ConfigDict(extra="forbid")


class PermissiveModel(BaseModel):
    """Base for event-stream models: extra fields are preserved."""

    model_config = ConfigDict(extra="allow")
