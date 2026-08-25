"""Perturbation specs (accent, noise, degradation, echo, behavior, barge-in)."""

from pydantic import Field

from ._base import StrictModel


class NoiseSpec(StrictModel):
    """Background-noise bed mixed under the user channel."""

    bed: str  # e.g. "cafe", "street"
    snr_db: float
    dynamic_events: bool = False  # C2/F2: Poisson event bursts over an >=8 min stitched base


class DegradationSpec(StrictModel):
    """Channel degradation: telephony round-trip plus lossy-network profile."""

    mulaw_8k: bool = False
    amr_wb: bool = False  # AMR-WB wideband codec simulation
    codec: str | None = None  # explicit codec tier: "mulaw", "g711", "alaw", "amr-wb"
    drop_pct: float = 0.0  # stochastic chunk drops, e.g. 0.5-2.0
    burst_loss: bool = False  # Gilbert-Elliott 2-state Markov burst packet loss
    loss_model: str = "bernoulli"  # "bernoulli" or "gilbert_elliott"
    p_gb: float = 0.0  # Gilbert-Elliott P(Good -> Bad) transition probability
    p_bg: float = 0.0  # Gilbert-Elliott P(Bad -> Good) transition probability
    jitter_ms: float = 0.0  # +/- jitter, e.g. 20-60
    jitter_profile: str = "uniform"  # "uniform", "voip", "cellular"
    volume_fluctuation: bool = False  # G1: slow seeded gain wander within +/-3 dB


class BargeInSpec(StrictModel):
    """Scripted user barge-in behavior."""

    prob: float = 0.0  # probability of interrupting an agent turn
    min_frac: float = 0.0  # earliest interruption point (fraction of turn)
    max_frac: float = 1.0  # latest interruption point (fraction of turn)
    # None preserves the historical stress-test behavior. Realistic presets
    # cap interruptions so a single call does not become a sequence of
    # permanently truncated agent turns.
    max_per_call: int | None = Field(default=None, ge=1)


class PerturbationSpec(StrictModel):
    """One perturbation condition applied to a trial. All axes optional."""

    id: str
    accent: str | None = None  # TTS voice/accent profile
    noise: NoiseSpec | None = None
    degradation: DegradationSpec | None = None
    # Acoustic feedback is explicit: enabling it in clean cells can make
    # Vertex VAD hear the model's own downlink and cancel otherwise complete
    # responses. The feedback renderer itself remains fixed and seeded.
    acoustic_echo: bool = False
    behavior: str | None = Field(default=None, description="persona_id override")
    barge_in: BargeInSpec | None = None
    seed: int | None = None  # seeded RNG per trial for reproducibility
