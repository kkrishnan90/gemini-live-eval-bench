"""Perturbation specs (axes: accent, noise, degradation, behavior, barge-in)."""

from pydantic import Field

from ._base import StrictModel


class NoiseSpec(StrictModel):
    """Background-noise bed mixed under the user channel."""

    bed: str  # e.g. "cafe", "street"
    snr_db: float


class DegradationSpec(StrictModel):
    """Channel degradation: telephony round-trip plus lossy-network profile."""

    mulaw_8k: bool = False
    drop_pct: float = 0.0  # stochastic chunk drops, e.g. 0.5-2.0
    jitter_ms: float = 0.0  # +/- jitter, e.g. 20-60


class BargeInSpec(StrictModel):
    """Scripted user barge-in behavior."""

    prob: float = 0.0  # probability of interrupting an agent turn
    min_frac: float = 0.0  # earliest interruption point (fraction of turn)
    max_frac: float = 1.0  # latest interruption point (fraction of turn)


class PerturbationSpec(StrictModel):
    """One perturbation condition applied to a trial. All axes optional."""

    id: str
    accent: str | None = None  # TTS voice/accent profile
    noise: NoiseSpec | None = None
    degradation: DegradationSpec | None = None
    behavior: str | None = Field(default=None, description="persona_id override")
    barge_in: BargeInSpec | None = None
    seed: int | None = None  # seeded RNG per trial for reproducibility
