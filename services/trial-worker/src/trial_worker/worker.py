"""The trial-worker runtime: one full simulated conversation (spec §7.1).

Wires the agent leg (§7.2), the user simulator (brain + TTS + turn policy,
§7.4), the audio bus (§7.3) and the mock tool executor (§6.2) into the
per-trial sequence of §7.1:

    open recorders → connect Live session → loop [brain decides → TTS →
    perturbation chain → continuous mic uplink → drain model turn(s), executing
    tool calls against the trial DB → playback clock plays agent audio →
    turn policy waits for playout end + persona gap → brain consumes the
    agent's output transcription] → brain calls end_call (or the trial hits
    its clock deadline) → finalize artifacts.

Agent-channel recording
-----------------------
``PlayoutQueue`` "plays" agent audio against the injected clock and invokes an
``on_quantum`` callback for every quantum it finishes playing.  The worker
supplies a lambda that calls ``recorder.record_agent(piece, start_ms=...)``
per quantum, so the agent WAV is built up exactly as audio is heard — with real
silence across starvation gaps and correct gap-fill when the playout clock
jumps forward.  :class:`AgentPlayoutTap` no longer writes WAV audio; it only
pins the flush position on ``interrupted`` (barge-in) and resets the
utterance-length accumulator on ``agent_speech_end`` so barge-in timing maths
stay accurate.  Playout events reach ``bus_events.jsonl``, the tap, and the
turn policy's speech-end waiters via :class:`TeeSink`.

Deadline strategy
-----------------
Every await in the conversation loop respects ``spec.max_duration_ms`` on the
*injected* clock: the loop checks the clock deadline between steps, and the
agent-turn drain is raced against a clock sleep (bounded by the §7.4 agent
silence budget and the remaining trial budget) so a silent model can never
hang the worker. A wall-time ``asyncio.timeout`` wraps the whole conversation
as a backstop only — the primary accounting is always the injected clock, so
trials are deterministic under ``VirtualClock``.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import inspect
import json
import random
from collections.abc import AsyncIterator, Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from audiobus import (
    MicStream,
    PlayoutQueue,
    TrialRecorder,
)
from audiobus.downlink import EchoStage, make_downlink_renderer
from audiobus.perturb import chain_and_directives
from audiobus.types import (
    BYTES_PER_SAMPLE,
    SAMPLE_RATE_AGENT,
    Clock,
    EventSink,
    WallClock,
)
from audiobus.uplink import resample_to_16k
from eval_mocks import MockTool, MockToolExecutor, ScenarioDB, completion_report, task_completion
from eval_schemas import AgentConfig, BargeInSpec, Persona, PerturbationSpec, Scenario

from .audit import AuditLog
from .config_builder import build_live_config
from .session import AgentLeg, LegCallbacks
from .simulator import (
    DEFAULT_BRAIN_MODEL,
    SimulatorBrain,
    SimulatorStateMachine,
    TurnPolicy,
    TurnTrigger,
    VertexLiveSimulatorBackend,
    make_simulator_backend,
)
from .simulator.perception import PerceptionFilter
from .simulator.policy import AGENT_SILENCE_TIMEOUT_MS_DEFAULT
from .tts import TtsAdapter, VoiceRegistry, make_adapter

try:  # W3 sibling module (realism plan §2); guarded until it lands mid-flight.
    from .simulator.disfluency import humanize
except ImportError:  # pragma: no cover - W3 integration tolerance
    humanize = None  # type: ignore[assignment]
try:  # W3 policy extension; guarded until it lands mid-flight.
    from .simulator.policy import BackchannelPolicy
except ImportError:  # pragma: no cover - W3 integration tolerance
    BackchannelPolicy = None  # type: ignore[assignment,misc]
try:  # G2 persona-behavior coupling presets; guarded until they land mid-flight.
    from .tts.registry import PERSONA_BEHAVIOR_PRESETS
except ImportError:  # pragma: no cover - W3 integration tolerance
    PERSONA_BEHAVIOR_PRESETS = {}  # type: ignore[assignment,misc]

__all__ = ["AgentPlayoutTap", "TeeSink", "TrialResult", "TrialSpec", "TrialWorker"]

#: end_reason recorded when the trial hits its max-duration deadline.
END_REASON_TIMEOUT = "timeout"
#: end_reason when the simulator itself failed (validation gate: infra rerun).
END_REASON_SIM_ERROR = "sim_error"
#: per-call budget for simulator brain requests (wall ms); one retry granted.
BRAIN_CALL_TIMEOUT_MS = 45_000.0
#: §11.4 realistic barge-in: maximum double-talk window before the bench
#: cuts agent playout itself (models a caller who keeps talking until the
#: agent yields; the server normally reacts well before this).
BARGE_IN_MAX_OVERLAP_MS = 2000.0
# A native Live agent normally begins responding within a couple of seconds.
# Four seconds is a human-plausible recovery threshold; the old path waited
# ten seconds in the drain and then another ten in TurnPolicy.
NATIVE_AGENT_SILENCE_TIMEOUT_MS = 4_000.0

#: noise SNR at or below which the simulated caller raises their voice
#: (Lombard effect) via the TTS style prompt.
LOMBARD_SNR_DB = 12.0

#: F1: noise SNR at which severity reaches zero (linear ramp 15 dB → 0 dB).
NOISE_SEVERITY_SNR_HIGH_DB = 15.0

#: F1: cap on the severity-scaled disfluency dose fed to ``humanize``.
MAX_HUMANIZE_INTENSITY = 2.5

#: D-BACKCHANNEL: probability that an agent utterance draws one caller
#: backchannel ("mm-hm" / "right") during its playout.
BACKCHANNEL_PROB = 0.35

#: D-BARGEIN: clean means no hidden behavioral perturbation. Barge-ins are
#: selected explicitly through ``bargein-natural-p20`` or a stress preset;
#: otherwise a clean cell can randomly chop an agent response and cease to be
#: a valid control. The TurnPolicy slot remains for explicit future profiles.
SPONTANEOUS_BARGE_IN_PROB_IMPATIENT = 0.0
SPONTANEOUS_BARGE_IN_PROB_DEFAULT = 0.0

#: Whether the W3-extended TurnPolicy already accepts the spontaneous slot
#: (mid-flight integration tolerance: omitted until the kwarg exists).
_TURN_POLICY_TAKES_SPONTANEOUS = (
    "spontaneous_barge_in_prob" in inspect.signature(TurnPolicy.__init__).parameters
)
#: F1 contract: TurnPolicy(..., noise_severity: float = 0.0). Tolerated absent
#: until the policy sibling lands; omitted keeps pre-contract policies working.
_TURN_POLICY_TAKES_NOISE_SEVERITY = (
    "noise_severity" in inspect.signature(TurnPolicy.__init__).parameters
)
#: F1 contract: SimulatorBrain(..., noise_severity: float | None = None).
_BRAIN_TAKES_NOISE_SEVERITY = (
    "noise_severity" in inspect.signature(SimulatorBrain.__init__).parameters
)
#: F1 contract: humanize(..., *, acoustic_cues=False) — delivery-cue flag.
_HUMANIZE_PARAMS: frozenset[str] = (
    frozenset(inspect.signature(humanize).parameters) if humanize is not None else frozenset()
)


# ------------------------------------------------------------------ spec/result


@dataclass
class TrialSpec:
    """Everything one trial needs (the orchestrator's message, spec §7.1)."""

    trial_id: str
    scenario: Scenario
    agent_config: AgentConfig
    artifacts_dir: Path
    perturbation: PerturbationSpec | None = None
    trial_index: int = 0
    max_duration_ms: float = 600_000.0
    brain_model_id: str = DEFAULT_BRAIN_MODEL
    tts_profile_name: str | None = None
    seed: int = 0
    persona: Persona | None = None
    #: D-BACKCHANNEL (F3, v0.10): murmur one short backchannel per agent
    #: utterance (prob BACKCHANNEL_PROB). ON by default now that the trace
    #: builder prices backchannels out of turn indexing (D1); opt out with
    #: False for legacy-fixture parity.
    enable_backchannels: bool = True
    #: D-MISHEAR: the caller's brain reads the agent transcript through the
    #: PerceptionFilter when a noise condition is active (simulator input
    #: only — never artifacts or judges' inputs).
    caller_mishears: bool = True
    #: Caller-generation backend selection. ``None`` preserves the legacy
    #: text-brain + Gemini TTS path. The schema layer may pass its strict
    #: SimulatorConfig model; worker code intentionally consumes it by
    #: attributes so schema releases remain independently deployable.
    simulator_config: Any | None = None
    #: Immutable snapshot hash supplied by fanout; persisted on the result
    #: through usage metadata so deployed artifacts can prove simulator parity.
    simulator_config_hash: str | None = None
    #: Immutable config+evidence-instrument series identity verified by the
    #: orchestrator before any worker resources are allocated.
    condition_evidence_series_key: str | None = None


@dataclass
class TrialResult:
    """What :meth:`TrialWorker.run` hands back to the orchestrator."""

    trial_id: str
    end_reason: str
    task_completion: int
    usage: dict[str, Any]
    artifacts: dict[str, str]
    resumed: bool
    tool_validity: dict[str, Any]


# ------------------------------------------------------------------- tee sink


class TeeSink:
    """EventSink that forwards to an inner sink and fans events out locally.

    The recorder's JSONL sink stays the single durable destination; the tee
    adds (a) per-event-type hooks (the :class:`AgentPlayoutTap` subscribes to
    ``agent_speech_end`` / ``interrupted`` to pin the flush position and clear
    the utterance-length accumulator; WAV audio is written by the
    ``PlayoutQueue`` ``on_quantum`` callback) and (b) awaitable speech-end
    waiters, which is exactly the ``AgentPlayout`` protocol hole the turn
    policy asks the Phase-4.4 wiring to fill.
    """

    #: event types that resolve wait_agent_speech_end() waiters.
    _SPEECH_END_TYPES = ("agent_speech_end", "interrupted")

    def __init__(self, inner: EventSink) -> None:
        self._inner = inner
        self._hooks: dict[str, list[Callable[[dict[str, Any]], None]]] = {}
        self._waiters: list[asyncio.Future[None]] = []

    def on(self, event_type: str, hook: Callable[[dict[str, Any]], None]) -> None:
        """Register a hook called (synchronously) for every ``event_type``."""
        self._hooks.setdefault(event_type, []).append(hook)

    def emit(self, event_type: str, timestamp_ms: float, /, **fields: Any) -> None:
        self._inner.emit(event_type, timestamp_ms, **fields)
        for hook in self._hooks.get(event_type, ()):
            hook(fields)
        if event_type in self._SPEECH_END_TYPES:
            waiters, self._waiters = self._waiters, []
            for waiter in waiters:
                if not waiter.done():
                    waiter.set_result(None)

    async def wait_agent_speech_end(self) -> None:
        """Resolve on the next ``agent_speech_end`` or ``interrupted`` event."""
        waiter: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._waiters.append(waiter)
        await waiter


# ------------------------------------------------------------- playout tap


class AgentPlayoutTap:
    """PlayoutQueue wrapper: tracks utterance length; pins flush on barge-in.

    Implements the agent leg's ``PlayoutLike`` (feed / mark / flush pass
    through to the queue) and the turn policy's ``AgentPlayout`` protocol
    (``is_playing`` + ``wait_agent_speech_end``).  Fed bytes are tracked per
    utterance so ``current_utterance_ms`` stays accurate for barge-in timing.
    WAV audio is written by the PlayoutQueue ``on_quantum`` callback (see
    module docstring); this class only pins the flush position on
    ``interrupted`` and clears the accumulator on ``agent_speech_end``.
    """

    def __init__(self, queue: PlayoutQueue, tee: TeeSink, recorder: TrialRecorder) -> None:
        self._queue = queue
        self._tee = tee
        self._recorder = recorder
        self._fed = bytearray()  # current utterance's bytes, in feed order
        self.total_fed_bytes = 0  # trial-lifetime counter (drain progress signal)
        #: latest agent-side turn hint fed to the queue (bus-event annotation).
        self.last_turn_hint: Any = None
        tee.on("agent_speech_end", lambda _f: self._fed.clear())
        tee.on("interrupted", self._on_interrupted)

    # -- PlayoutLike (driven by the agent leg) --------------------------------

    def feed(self, chunk: bytes, *, turn_hint: Any = None) -> None:
        self._fed.extend(chunk)
        self.total_fed_bytes += len(chunk)
        if turn_hint is not None:
            self.last_turn_hint = turn_hint
        self._queue.feed(chunk, turn_hint=turn_hint)

    def mark_turn_audio_complete(self) -> None:
        self._queue.mark_turn_audio_complete()

    def flush(self, cause: str = "unspecified") -> dict[str, float] | None:
        """Stop playout and discard buffered audio, forwarding ``cause`` provenance.

        Args:
            cause: token identifying which call site triggered the cut.  Passed
                directly to :meth:`PlayoutQueue.flush` and emitted on the
                ``interrupted`` bus event.  Vocabulary: ``server_yield``,
                ``bench_deadline``, ``bench_bargein_backstop``, ``unspecified``.
        """
        return self._queue.flush(cause=cause)

    # -- AgentPlayout (driven by the turn policy) ------------------------------

    @property
    def is_playing(self) -> bool:
        return self._queue.is_playing

    @property
    def current_utterance_ms(self) -> float:
        """Duration of the current utterance's audio *fed so far* (24 kHz).

        Used as the utterance-duration estimate for the §11.4 barge-in
        timing. With a real session the turn's audio may still be streaming
        when the estimate is read, so this is a lower bound — the barge-in
        then lands earlier within the turn than the drawn fraction, which is
        an accepted approximation (the true total is unknowable up front).
        """
        return len(self._fed) / BYTES_PER_SAMPLE / SAMPLE_RATE_AGENT * 1000.0

    async def wait_agent_speech_end(self) -> None:
        if not self._queue.is_playing and self._queue.depth_ms <= 0:
            return  # nothing pending: the utterance already resolved
        await self._tee.wait_agent_speech_end()

    # -- recording hook (driven by the tee) ------------------------------------

    def _on_interrupted(self, _fields: dict[str, Any]) -> None:
        # Audio is already on disk as played (PlayoutQueue.on_quantum);
        # only the flush position needs pinning.
        self._recorder.record_agent_flush()
        self._fed.clear()


# --------------------------------------------------------------------- worker


class StreamedUtterance:
    """Eagerly-buffered streaming-synthesis handle for one caller utterance.

    Construction starts pulling TTS blocks immediately, so when the reply is
    prefetched, synthesis runs under the tail of agent playback; MicStream
    then consumes the buffered blocks via ``async for``. ``aclose`` is
    idempotent and safe on half-consumed streams.
    """

    def __init__(self, blocks: AsyncIterator[bytes]) -> None:
        self._source = blocks
        self._queue: asyncio.Queue[bytes | None | BaseException] = asyncio.Queue()
        self._task = asyncio.ensure_future(self._fill())

    async def _fill(self) -> None:
        try:
            async for block in self._source:
                self._queue.put_nowait(block)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # surfaced to the consumer, not lost
            self._queue.put_nowait(exc)
        else:
            self._queue.put_nowait(None)

    async def __aiter__(self) -> AsyncIterator[bytes]:
        while True:
            item = await self._queue.get()
            if item is None:
                return
            if isinstance(item, BaseException):
                raise item
            yield item

    async def aclose(self) -> None:
        if not self._task.done():
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        aclose = getattr(self._source, "aclose", None)
        if aclose is not None:
            with contextlib.suppress(Exception):
                await aclose()


class TrialWorker:
    """Runs one trial end to end and returns a :class:`TrialResult`."""

    async def run(
        self,
        spec: TrialSpec,
        *,
        live_client: Any,
        genai_client: Any,
        toolset: list[MockTool],
        simulator_live_client: Any = None,
        tts_client: Any = None,
        tts_adapter: TtsAdapter | None = None,
        clock: Clock | None = None,
        db_ignore_fields: Iterable[str] = (),
    ) -> TrialResult:
        """Execute the §7.1 per-trial sequence.

        Args:
            spec: the trial spec from the orchestrator.
            live_client: genai client for the Live session (agent leg).
            genai_client: genai client for the simulator brain (and, when
                the profile is a ``gemini_tts`` one, TTS synthesis).
            toolset: the scenario's mock tools (e.g. ``airline_toolset()``);
                caller-resolved so the worker stays use-case agnostic.
            simulator_live_client: optional Vertex Live client for the caller
                session. Defaults to ``live_client`` so production reuses the
                correctly regionalized Vertex client while opening a wholly
                separate websocket/session. Tests may inject a second fake.
            tts_client: Cloud TTS async client for ``chirp3_hd`` profiles.
            tts_adapter: explicit adapter override (tests inject fakes here);
                when None one is built from the voice registry.
            clock: single trial clock (WallClock default; VirtualClock in
                tests).
            db_ignore_fields: incidental-field patterns excluded from Task
                Completion hashing (e.g. ``eval_mocks.airline
                .AIRLINE_IGNORE_FIELDS``).
        """
        clock = clock if clock is not None else WallClock()
        artifacts_dir = Path(spec.artifacts_dir)
        # D-MASTER/D-DRY: the caller-heard downlink rendering feeds
        # agent_heard.wav (and the mono master); user_dry.wav captures the
        # pre-chain uplink truth via MicStream(on_raw=...).
        renderer = make_downlink_renderer(spec.seed)
        native_backend_cell: list[VertexLiveSimulatorBackend] = []

        def render_caller_heard(pcm: bytes) -> bytes:
            heard = renderer(pcm)
            # Called only from PlayoutQueue.on_quantum -> record_agent, so the
            # simulator sees completed playout truth, never generated queue
            # tails that a later interruption flushes.
            if native_backend_cell:
                native_backend_cell[0].feed_downlink_quantum(heard)
            return heard

        recorder = TrialRecorder(
            artifacts_dir,
            clock,
            downlink_transform=render_caller_heard,
        )

        # 1-2. Trial DB + executor; audit log, perturbation chain.
        # Non-chain axes come back as directives (spec §11): accent = TTS
        # voice profile, behavior = persona override, barge-in = policy hook.
        chain, directives = chain_and_directives(spec.perturbation)
        # D-ECHO is an explicit perturbation. It must never contaminate a
        # clean control: a continuously open synthetic mic can feed the
        # model's own downlink back into Vertex VAD and cancel its response.
        echo_stage: EchoStage | None = None
        if spec.perturbation is not None and spec.perturbation.acoustic_echo:
            echo_stage = EchoStage(seed=spec.seed)
            chain.stages.append(echo_stage)
        chain.reset()
        if directives.persona_override:
            # §11.4 behavioral axis: the perturbation condition's persona
            # wins over the spec/scenario persona (acoustics held fixed).
            persona = _persona_from_behavior(directives.persona_override)
        else:
            persona = spec.persona or Persona(
                persona_id=spec.scenario.persona_id or "persona-default"
            )
        db = ScenarioDB(spec.scenario, ignore_fields=db_ignore_fields)
        executor = MockToolExecutor(toolset, db, spec.scenario)
        audit = AuditLog(artifacts_dir / "audit_log.jsonl", clock)
        simulator_state = SimulatorStateMachine(
            spec.scenario,
            spec.simulator_config,
            audit_callback=lambda event_type, payload: audit.emit(
                event_type,
                payload=payload,
            ),
        )

        def push_canonical_db_truth(reason: str) -> None:
            simulator_state.observe_canonical_db_truth(
                db.canonical_hash() == db.hash_of(spec.scenario.ground_truth_db),
                reason=reason,
            )

        push_canonical_db_truth("initial_state")
        simulator_backend = make_simulator_backend(
            spec.simulator_config,
            state=simulator_state,
            audit=audit,
        )
        if simulator_backend is not None:
            # Factory currently has one native implementation; the explicit
            # assertion keeps a future backend from silently entering a path
            # whose sample-rate/lifecycle contract it does not implement.
            if not isinstance(simulator_backend, VertexLiveSimulatorBackend):
                raise TypeError(f"unsupported native simulator {type(simulator_backend)!r}")
            simulator_backend.configure_caller_perception(
                snr_db=(
                    spec.perturbation.noise.snr_db
                    if spec.caller_mishears
                    and spec.perturbation is not None
                    and spec.perturbation.noise is not None
                    else None
                ),
                seed=spec.seed,
            )
            native_backend_cell.append(simulator_backend)

        # 3. Playout queue -> tee sink -> recorder; agent WAV written per-quantum.
        tee = TeeSink(recorder.events)
        # Register causal-evidence hooks before AgentLeg exists, so the first
        # generated turn cannot outrun transcript/playout pairing.
        tee.on("agent_speech_end", lambda _fields: simulator_state.observe_agent_playout_end())
        tee.on(
            "interrupted",
            lambda _fields: simulator_state.discard_agent_playout("interrupted_or_flush"),
        )

        def on_agent_quantum(piece: bytes, start_ms: float) -> None:
            recorder.record_agent(piece, start_ms=start_ms)
            try:
                # D-ECHO feed: the echo stage listens to what was actually
                # played (resampled to the uphill rate); never break playout.
                if echo_stage is not None:
                    echo_stage.push_agent(resample_to_16k(piece, SAMPLE_RATE_AGENT))
            except Exception:  # noqa: BLE001 — echo is best-effort garnish
                pass

        queue = PlayoutQueue(clock, tee, on_quantum=on_agent_quantum)
        tap = AgentPlayoutTap(queue, tee, recorder)

        # 4. Agent leg: config under test + executor/transcript callbacks.
        transcript_parts: list[str] = []
        call_seq = iter(range(1_000_000))

        async def on_tool_call(call: Any) -> dict[str, Any]:
            call_id = call.id or f"call-{next(call_seq)}"
            result = await executor.execute(call_id, call.name, dict(call.args or {}))
            record = next(
                (
                    observed
                    for observed in reversed(executor.call_log)
                    if observed.tool_call_id == call_id
                ),
                None,
            )
            if record is None:
                raise RuntimeError("executor call log lost tool-call ordering")
            simulator_state.observe_tool_result(
                call_id,
                call.name,
                result,
                arguments=record.args,
                classification=record.classification,
            )
            push_canonical_db_truth("tool_execution")
            return result

        def on_tool_call_cancellation(tool_call_ids: list[str]) -> None:
            # ScenarioDB rollback happens inside executor.cancel. Only after
            # that journal has been applied may state revoke the evidence and
            # receive the post-rollback canonical truth value.
            executor.cancel(tool_call_ids)
            simulator_state.cancel_tool_results(tool_call_ids)
            push_canonical_db_truth("tool_cancellation_rollback")

        def on_output_transcription(text: str, finished: bool) -> None:
            transcript_parts.append(text)
            simulator_state.observe_agent_output(text, finished)

        callbacks = LegCallbacks(
            on_tool_call=on_tool_call,
            on_tool_call_cancellation=on_tool_call_cancellation,
            on_output_transcription=on_output_transcription,
        )
        leg = AgentLeg(
            spec.agent_config.model,
            build_live_config(spec.agent_config),
            clock,
            audit,
            tap,
            callbacks,
        )

        # 5. Simulator: brain + voice + mic + turn policy.
        # F1: SNR-conditioned severity (0..1) couples the policy, the brain's
        # struggle mode and the disfluency dose; 0.0 without a noise axis.
        noise = spec.perturbation.noise if spec.perturbation is not None else None
        noise_severity = _noise_severity(noise.snr_db if noise is not None else None)
        brain_kwargs: dict[str, Any] = {}
        if noise_severity > 0.0 and _BRAIN_TAKES_NOISE_SEVERITY:
            brain_kwargs["noise_severity"] = noise_severity
        brain = SimulatorBrain(
            genai_client, spec.scenario, persona, model_id=spec.brain_model_id, **brain_kwargs
        )
        registry = VoiceRegistry()
        # Voice precedence: explicit spec override > §11.1 accent directive
        # > persona-derived default. This is the BASE profile: B1 rotates a
        # per-turn variant off it inside _prepare_reply.
        if spec.tts_profile_name:
            base_profile = registry.get(spec.tts_profile_name)
        elif directives.accent_profile:
            base_profile = registry.get(directives.accent_profile)
        else:
            base_profile = registry.for_persona(persona)
        # §11.2 Lombard effect: callers in loud environments speak louder and
        # more deliberately — the vocal-effort half of the scene. The effort
        # text composes AFTER the B1 per-turn variant selection (see
        # _prepare_reply); backchannels reuse the trial-level composed profile.
        lombard_effort: str | None = None
        if noise is not None and noise.snr_db <= LOMBARD_SNR_DB:
            lombard_effort = (
                "You are on the phone from a very loud place; speak noticeably "
                "louder, slower and more deliberately, raising your voice to be "
                "heard over heavy background noise"
                if noise.snr_db <= 5.0
                else "You are calling from a noisy place; speak a bit louder and "
                "more clearly than usual over the steady background noise"
            )
        backchannel_profile = _with_lombard_effort(base_profile, lombard_effort)
        adapter = tts_adapter or make_adapter(
            base_profile, genai_client=genai_client, tts_client=tts_client
        )
        # F1 humanize dose: acoustic delivery cues under active noise, with the
        # intensity ramped by severity and any G2 persona preset multiplier.
        disfluency_factor = _persona_disfluency_factor(persona.persona_id)
        humanize_kwargs: dict[str, Any] = {
            "intensity": min(1.0 + noise_severity, MAX_HUMANIZE_INTENSITY) * disfluency_factor
        }
        if "acoustic_cues" in _HUMANIZE_PARAMS:
            humanize_kwargs["acoustic_cues"] = noise_severity > 0.0

        async def send_uphill(chunk: bytes) -> None:
            # Record FIRST (the mic keeps running even mid-reconnect), then
            # send; user.wav is exactly the post-chain stream, gapless.
            if not chunk:
                return
            recorder.record_user(chunk)
            await leg.send_audio(chunk)

        mic = MicStream(
            clock,
            tee,
            send_uphill,
            chain=chain,
            on_raw=recorder.record_user_dry,  # D-DRY: pre-chain TTS truth
        )

        # D-MISHEAR: one perception filter per trial; applied at every
        # agent→brain transcript handoff while caller_mishears is set.
        perception = (
            PerceptionFilter(noise.snr_db if noise is not None else None, spec.seed)
            if spec.caller_mishears
            else None
        )
        # D-BACKCHANNEL: at most one murmur per agent utterance, behind the
        # spec flag (default off) so metrics can't silently shift.
        backchannel_policy = (
            BackchannelPolicy(random.Random(f"backchannel:{spec.seed}"), prob=BACKCHANNEL_PROB)
            if spec.enable_backchannels and BackchannelPolicy is not None
            else None
        )

        # D-BARGEIN: explicitly selected barge-ins are merged with the
        # policy's optional spontaneous slot — earliest wins. Production
        # clean cells set the spontaneous probabilities to zero, so condition
        # assignment (not hidden RNG) owns whether an interruption can occur.
        # The policy is resolved lazily via a cell because TurnPolicy itself
        # receives the hook at construction.
        scripted_barge_in = _barge_in_hook(directives.barge_in, spec.seed)
        policy_cell: list[TurnPolicy] = []

        turn_policy_kwargs: dict[str, Any] = {}
        if _TURN_POLICY_TAKES_SPONTANEOUS:
            turn_policy_kwargs["spontaneous_barge_in_prob"] = (
                SPONTANEOUS_BARGE_IN_PROB_IMPATIENT
                if persona.patience == "impatient"
                else SPONTANEOUS_BARGE_IN_PROB_DEFAULT
            )
        if _TURN_POLICY_TAKES_NOISE_SEVERITY:  # F1: scales interruption prob/tails
            turn_policy_kwargs["noise_severity"] = noise_severity
        policy = TurnPolicy(
            clock,
            spec.seed,
            persona=persona,
            barge_in_hook=_merged_barge_in_hook(
                scripted_barge_in,
                lambda: policy_cell[0] if policy_cell else None,
                lambda: tap.current_utterance_ms,
            ),
            **turn_policy_kwargs,
        )
        policy_cell.append(policy)

        # 6. Conversation loop (wall-time backstop; clock is primary).
        deadline_ms = clock.now_ms() + spec.max_duration_ms
        backstop_s = spec.max_duration_ms / 1000.0 + 60.0
        end_reason = END_REASON_TIMEOUT
        queue.start()
        try:
            try:
                async with asyncio.timeout(backstop_s), leg.connect(live_client):
                    if simulator_backend is not None:
                        async with simulator_backend.connect(simulator_live_client or live_client):
                            end_reason = await self._converse_live_native(
                                mic=mic,
                                recorder=recorder,
                                backend=simulator_backend,
                                policy=policy,
                                leg=leg,
                                tap=tap,
                                tee=tee,
                                clock=clock,
                                deadline_ms=deadline_ms,
                            )
                    else:
                        mic.start()
                        end_reason = await self._converse(
                            mic=mic,
                            brain=brain,
                            adapter=adapter,
                            registry=registry,
                            base_profile=base_profile,
                            lombard_effort=lombard_effort,
                            backchannel_profile=backchannel_profile,
                            policy=policy,
                            leg=leg,
                            tap=tap,
                            tee=tee,
                            clock=clock,
                            deadline_ms=deadline_ms,
                            transcript_parts=transcript_parts,
                            trial_seed=spec.seed,
                            perception=perception,
                            backchannel=backchannel_policy,
                            humanize_kwargs=humanize_kwargs,
                        )
                    # Stop the continuous microphone/noise grid and pin the
                    # audible call end before Live websocket teardown.
                    await mic.aclose()
                    recorder.seal_timeline()
            except TimeoutError:
                end_reason = END_REASON_TIMEOUT
        finally:
            # If the deadline cut an utterance mid-play, persist the heard
            # part and pin a flush marker before closing the WAV.
            if queue.is_playing or queue.depth_ms > 0:
                queue.flush(cause="bench_deadline")
            await mic.aclose()
            await queue.aclose()
            recorder.close()
            audit.close()

        # 7. Finalize: final DB, completion report, usage from audit rows.
        final_db_path = artifacts_dir / "final_db.json"
        final_db_path.write_text(json.dumps(db.data, indent=2) + "\n", encoding="utf-8")
        report = completion_report(db, spec.scenario.ground_truth_db)
        report["diffs"] = [dataclasses.asdict(diff) for diff in report["diffs"]]
        completion_path = artifacts_dir / "completion.json"
        completion_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        artifacts = {
            "user_wav": str(recorder.user.path),
            "agent_wav": str(recorder.agent.path),
            "conversation_wav": str(artifacts_dir / TrialRecorder.CONVERSATION_WAV),
            "bus_events": str(recorder.events.path),
            "audit_log": str(audit.path),
            "manifest": str(artifacts_dir / TrialRecorder.MANIFEST_JSON),
            "final_db": str(final_db_path),
            "completion": str(completion_path),
        }
        result_path = artifacts_dir / "trial_result.json"
        artifacts["trial_result"] = str(result_path)
        usage = _usage_summary(audit.path, include_legs=simulator_backend is not None)
        usage["condition_evidence"] = simulator_state.evidence_summary()
        if spec.condition_evidence_series_key is not None:
            usage["condition_evidence"]["instrument_series_key"] = (
                spec.condition_evidence_series_key
            )
        if spec.simulator_config_hash is not None:
            usage["simulator_config_hash"] = spec.simulator_config_hash
        result = TrialResult(
            trial_id=spec.trial_id,
            end_reason=end_reason,
            task_completion=task_completion(db, spec.scenario.ground_truth_db),
            usage=usage,
            artifacts=artifacts,
            resumed=leg.resumed,
            tool_validity=executor.validity_summary(),
        )
        result_path.write_text(
            json.dumps(dataclasses.asdict(result), indent=2) + "\n", encoding="utf-8"
        )
        return result

    # ------------------------------------------------------------ conversation

    async def _converse_live_native(
        self,
        *,
        mic: MicStream,
        recorder: TrialRecorder,
        backend: VertexLiveSimulatorBackend,
        policy: TurnPolicy,
        leg: AgentLeg,
        tap: AgentPlayoutTap,
        tee: TeeSink,
        clock: Clock,
        deadline_ms: float,
    ) -> str:
        """Conversation loop for a persistent native-audio caller session.

        The downlink does not use output transcription as a shortcut. Played
        caller-heard PCM enters ``backend`` through the recorder transform;
        this loop only closes the activity at the playout-driven turn point.
        Returned 24 kHz caller audio is resampled and handed to ``MicStream``,
        preserving every existing uplink perturbation, echo and recorder tap.

        For a controlled scripted barge-in, the policy's fractional trigger
        closes the simulator's downlink activity but does not flush evaluated
        agent playout. The simulator therefore receives only the causal prefix
        while the evaluated call continues. A barge-in is committed only when
        caller audio actually reaches MicStream; the caller then overlaps the
        still-playing agent, sends ActivityEnd, and gives the evaluated model
        a bounded window to yield. This prevents generation latency or a pure
        ``end_call`` tool turn from creating an inaudible fake interruption.
        Naturalistic mode delegates activity timing/backchannels to Vertex
        automatic VAD/proactive audio.
        """
        drain_task: asyncio.Task[bool] | None = None
        turn_index = 0

        async def generate_and_play(*, initial: bool = False, overlap: bool = False) -> Any:
            nonlocal turn_index
            # Ordinary caller turns are transactional: validate the complete
            # provider utterance before it reaches the evaluated model or
            # recorder. Intentional barge-ins remain truly streamed so their
            # onset can causally overlap live agent playout.
            stream = await backend.start_turn(initial=initial, streaming=overlap)
            candidate_turn = turn_index + 1
            tee.emit(
                "simulator_native_generation_start",
                clock.now_ms(),
                params={"turn": candidate_turn, "streamed": True},
            )
            onset_event = asyncio.Event()
            result_task: asyncio.Task[Any] | None = None
            if initial:
                # The first caller realization is transactional and may be
                # regenerated before the call exists. Keep the mic/recorder
                # stopped until a complete validated utterance is ready, then
                # make its onset sample zero for audible playback.
                result = await stream.result()
                recorder.rebase_start_time()
                mic.start()
                speak_task = asyncio.create_task(
                    mic.speak_stream(
                        stream.pcm_16k_blocks(),
                        turn_index=candidate_turn,
                        started=onset_event,
                    )
                )
            else:
                speak_task = asyncio.create_task(
                    mic.speak_stream(
                        stream.pcm_16k_blocks(),
                        turn_index=candidate_turn,
                        started=onset_event,
                    )
                )
                result_task = asyncio.create_task(stream.result())
            overlap_started_ms: float | None = None
            try:
                if overlap:
                    onset_waiter = asyncio.create_task(onset_event.wait())
                    await asyncio.wait(
                        {speak_task, onset_waiter},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if onset_waiter.done() and not speak_task.done() and tap.is_playing:
                        overlap_started_ms = clock.now_ms()
                        tee.emit(
                            "simulator_barge_in_trigger",
                            overlap_started_ms,
                            params={
                                "backend": "gemini_live_native",
                                "fed_downlink_bytes": backend.fed_downlink_bytes,
                            },
                        )
                    elif onset_waiter.done() and not speak_task.done():
                        tee.emit(
                            "simulator_barge_in_missed",
                            clock.now_ms(),
                            params={"backend": "gemini_live_native"},
                        )
                    if not onset_waiter.done():
                        onset_waiter.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await onset_waiter

                if result_task is not None:
                    result = await result_task
                await speak_task
                if result.pcm_24k:
                    await leg.end_audio_stream()
                if overlap_started_ms is not None and tap.is_playing:
                    elapsed_ms = clock.now_ms() - overlap_started_ms
                    remaining_ms = max(0.0, BARGE_IN_MAX_OVERLAP_MS - elapsed_ms)
                    if remaining_ms > 0.0:
                        waiter = asyncio.create_task(tap.wait_agent_speech_end())
                        try:
                            await _race_clock(clock, waiter, remaining_ms)
                        finally:
                            if not waiter.done():
                                waiter.cancel()
                                with contextlib.suppress(asyncio.CancelledError):
                                    await waiter
                    if tap.is_playing:
                        tap.flush(cause="bench_bargein_backstop")
            finally:
                if not speak_task.done():
                    await _acancel(speak_task)
                if result_task is not None and not result_task.done():
                    await _acancel(result_task)
            if result.pcm_24k:
                turn_index += 1
                tee.emit(
                    "user_speech",
                    clock.now_ms(),
                    speaker="user",
                    turn=turn_index,
                    text=result.text or "[native caller audio]",
                    simulator_backend="gemini_live_native",
                    simulator_action_id=result.action_id,
                    streamed=True,
                )
            return result

        try:
            backend.prime_transactional_prefetches()
            turn = await generate_and_play(initial=True)
            while True:
                if clock.now_ms() >= deadline_ms:
                    return END_REASON_TIMEOUT

                if turn.end_call:
                    # A pure end_call tool may arrive after the policy armed a
                    # speculative barge-in but without caller audio. Preserve
                    # the agent's audible closing turn instead of ending the
                    # recording mid-word.
                    if tap.is_playing:
                        waiter = asyncio.create_task(tap.wait_agent_speech_end())
                        remaining_ms = max(0.0, deadline_ms - clock.now_ms())
                        try:
                            await _race_clock(clock, waiter, remaining_ms)
                        finally:
                            if not waiter.done():
                                waiter.cancel()
                                with contextlib.suppress(asyncio.CancelledError):
                                    await waiter
                        if tap.is_playing:
                            tap.flush(cause="bench_deadline")
                    return turn.end_reason or "goal_resolved"
                if not turn.pcm_24k:
                    tee.emit(
                        "simulator_empty_turn",
                        clock.now_ms(),
                        params={"backend": "gemini_live_native", "turn": turn_index + 1},
                    )
                    return END_REASON_SIM_ERROR

                if clock.now_ms() >= deadline_ms:
                    return END_REASON_TIMEOUT

                # Arm the downlink immediately before the evaluated agent may
                # answer. The render tap then supplies only completed quanta.
                fed_before = tap.total_fed_bytes
                # Speculatively synthesize the deterministic next caller
                # action while the evaluated agent speaks. The backend keeps
                # it quarantined and rechecks real tool/audio evidence before
                # any sample can reach the mic.
                backend.begin_transactional_prefetch()
                response_wait = asyncio.create_task(
                    self._drain_agent_response(
                        leg,
                        tap,
                        drain_task,
                        fed_before,
                        clock,
                        deadline_ms,
                        silence_timeout_ms=NATIVE_AGENT_SILENCE_TIMEOUT_MS,
                    )
                )
                try:
                    # The evaluated-agent receive and caller-only context
                    # reset are independent. Running them together hides
                    # simulator reconnect latency under real agent playout.
                    await backend.prepare_for_agent_response()
                except BaseException:
                    await _acancel(response_wait)
                    raise
                backend.begin_downlink_activity()
                drain_task = await response_wait
                if tap.total_fed_bytes <= fed_before:
                    # The drain already spent the complete native silence
                    # budget. Do not wait that timeout a second time.
                    trigger = TurnTrigger.AGENT_SILENT_TIMEOUT
                elif not tap.is_playing:
                    # Agent audio completed while the caller-only context was
                    # pre-reset. Its turn is already over; do not wait for a
                    # second speech start that will never come.
                    trigger = TurnTrigger.AGENT_FINISHED
                else:
                    trigger = await policy.wait_for_turn(
                        tap,
                        utterance_duration_ms=tap.current_utterance_ms or None,
                    )
                if trigger is TurnTrigger.BARGE_IN:
                    tee.emit(
                        "simulator_barge_in_armed",
                        clock.now_ms(),
                        params={
                            "backend": "gemini_live_native",
                            "fed_downlink_bytes": backend.fed_downlink_bytes,
                        },
                    )
                await backend.finish_downlink_activity()
                if clock.now_ms() >= deadline_ms:
                    return END_REASON_TIMEOUT
                turn = await generate_and_play(overlap=trigger is TurnTrigger.BARGE_IN)
        finally:
            leg.stop()
            if drain_task is not None:
                await _acancel(drain_task)

    async def _brain_call(
        self,
        brain: SimulatorBrain,
        agent_said: str,
        tee: TeeSink,
        clock: Clock,
        deadline_ms: float,
    ) -> Any:
        """Brain request with a hard timeout + one retry.

        A hung generate_content call must never stall the trial (observed
        live: turn-2 brain call never returned while the session stayed open
        until the trial deadline). Timings are emitted as bus events so
        stalls are visible in artifacts.
        """
        for attempt in (1, 2):
            budget_ms = min(BRAIN_CALL_TIMEOUT_MS, deadline_ms - clock.now_ms())
            if budget_ms <= 0:
                raise TimeoutError("trial deadline reached before brain call")
            tee.emit("sim_brain_start", clock.now_ms(), params={"attempt": attempt})
            try:
                turn = await asyncio.wait_for(brain.next_utterance(agent_said), budget_ms / 1000.0)
            except TimeoutError:
                tee.emit("sim_brain_timeout", clock.now_ms(), params={"attempt": attempt})
                if attempt == 2:
                    raise
                continue
            tee.emit("sim_brain_end", clock.now_ms(), params={"attempt": attempt})
            return turn
        raise AssertionError("unreachable")

    async def _converse(
        self,
        *,
        mic: MicStream,
        brain: SimulatorBrain,
        adapter: TtsAdapter,
        registry: VoiceRegistry,
        base_profile: Any,
        lombard_effort: str | None,
        backchannel_profile: Any,
        policy: TurnPolicy,
        leg: AgentLeg,
        tap: AgentPlayoutTap,
        tee: TeeSink,
        clock: Clock,
        deadline_ms: float,
        transcript_parts: list[str],
        trial_seed: int = 0,
        perception: PerceptionFilter | None = None,
        backchannel: Any = None,
        humanize_kwargs: dict[str, Any] | None = None,
    ) -> str:
        """§7.1 loop body. Returns the end_reason."""
        try:
            return await self._converse_inner(
                mic=mic,
                brain=brain,
                adapter=adapter,
                registry=registry,
                base_profile=base_profile,
                lombard_effort=lombard_effort,
                backchannel_profile=backchannel_profile,
                policy=policy,
                leg=leg,
                tap=tap,
                tee=tee,
                clock=clock,
                deadline_ms=deadline_ms,
                transcript_parts=transcript_parts,
                trial_seed=trial_seed,
                perception=perception,
                backchannel=backchannel,
                humanize_kwargs=humanize_kwargs,
            )
        except TimeoutError:
            # _converse_inner's own finally already stopped the leg and
            # cancelled any pending drain task.
            return END_REASON_TIMEOUT if clock.now_ms() >= deadline_ms else END_REASON_SIM_ERROR

    async def _converse_inner(
        self,
        *,
        mic: MicStream,
        brain: SimulatorBrain,
        adapter: TtsAdapter,
        registry: VoiceRegistry,
        base_profile: Any,
        lombard_effort: str | None,
        backchannel_profile: Any,
        policy: TurnPolicy,
        leg: AgentLeg,
        tap: AgentPlayoutTap,
        tee: TeeSink,
        clock: Clock,
        deadline_ms: float,
        transcript_parts: list[str],
        trial_seed: int = 0,
        perception: PerceptionFilter | None = None,
        backchannel: Any = None,
        humanize_kwargs: dict[str, Any] | None = None,
    ) -> str:
        drain_task: asyncio.Task[bool] | None = None
        reply_task: asyncio.Task[tuple[Any, bytes | StreamedUtterance]] | None = None
        bc_task: asyncio.Task[None] | None = None
        pcm: bytes | StreamedUtterance = b""
        turn_index = 0
        overlap = False  # True when the preceding trigger was BARGE_IN
        try:
            # Simulator opens (spec: agent speaks first only when its system
            # instruction prompts a greeting; the bench default is user-first).
            brain_turn, pcm = await self._prepare_reply(
                brain,
                adapter,
                base_profile,
                registry,
                lombard_effort,
                "",
                tee,
                clock,
                deadline_ms,
                trial_seed=trial_seed,
                turn_index=turn_index,
                humanize_kwargs=humanize_kwargs,
            )
            while True:
                if brain_turn.end_call:
                    return brain_turn.end_reason or "goal_resolved"
                if clock.now_ms() >= deadline_ms:
                    return END_REASON_TIMEOUT

                fed_before = tap.total_fed_bytes
                if brain_turn.text:
                    turn_index += 1
                    # §7.5: the brain's exact output is the user's INTENDED text.
                    tee.emit(
                        "user_speech",
                        clock.now_ms(),
                        speaker="user",
                        turn=turn_index,
                        text=brain_turn.text,
                    )
                    # Create the onset event before building the coroutine so
                    # it can be passed through to MicStream.  The event fires
                    # at the exact grid tick when user_speech_start is emitted
                    # (i.e. when the prefill gate passes), not at enqueue time.
                    onset_event: asyncio.Event = asyncio.Event()
                    speak = (
                        mic.speak_stream(pcm, turn_index=turn_index, started=onset_event)
                        if isinstance(pcm, StreamedUtterance)
                        else mic.speak(pcm, turn_index=turn_index, started=onset_event)
                    )
                    speak_task = asyncio.ensure_future(speak)
                    try:
                        if overlap and tap.is_playing:
                            # §11.4 double-talk: anchor the BARGE_IN_MAX_OVERLAP_MS
                            # window at ACTUAL speech onset, not at TTS enqueue.
                            # With slow synthesis the prefill gate can hold for
                            # seconds; starting the timer at enqueue would flush
                            # the agent before the caller speaks.
                            #
                            # Step 1: wait for onset OR speak_task completion
                            # (whichever first).  If speak_task finishes first
                            # the utterance was empty/cancelled — skip overlap.
                            onset_waiter: asyncio.Future[None] = asyncio.ensure_future(
                                onset_event.wait()
                            )
                            await asyncio.wait(
                                {speak_task, onset_waiter},
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                            if not onset_waiter.done():
                                onset_waiter.cancel()
                                with contextlib.suppress(asyncio.CancelledError):
                                    await onset_waiter
                            if not speak_task.done():
                                # Step 2: onset reached — run the double-talk
                                # window from NOW (i.e. from actual speech onset).
                                # Commit provenance for the drilldown classifier:
                                # a subsequent server_yield cut within the
                                # double-talk window is a genuine caller
                                # barge-in, not a spontaneous model yield. The
                                # native path emits the same event at onset
                                # commit (see generate_and_play above).
                                if tap.is_playing:
                                    tee.emit(
                                        "simulator_barge_in_trigger",
                                        clock.now_ms(),
                                        params={"backend": "tts_legacy"},
                                    )
                                else:
                                    tee.emit(
                                        "simulator_barge_in_missed",
                                        clock.now_ms(),
                                        params={"backend": "tts_legacy"},
                                    )
                                waiter = asyncio.ensure_future(tee.wait_agent_speech_end())
                                try:
                                    await _race_clock(clock, waiter, BARGE_IN_MAX_OVERLAP_MS)
                                finally:
                                    if not waiter.done():
                                        waiter.cancel()
                                        with contextlib.suppress(asyncio.CancelledError):
                                            await waiter
                                if tap.is_playing:
                                    tap.flush(
                                        cause="bench_bargein_backstop"
                                    )  # model refused to yield: cut now
                        await speak_task
                        await leg.end_audio_stream()
                    finally:
                        if not speak_task.done():
                            speak_task.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await speak_task
                        await self._drain_stream_cleanup(pcm)
                    overlap = False  # this turn's overlap consumed

                if clock.now_ms() >= deadline_ms:
                    return END_REASON_TIMEOUT

                # Drain agent turn(s): tool-call-only turns are drained again
                # until one delivers audio (or the silence/trial budget runs
                # out — the policy then converts silence into a turn trigger).
                drain_task = await self._drain_agent_response(
                    leg, tap, drain_task, fed_before, clock, deadline_ms
                )
                if drain_task is None:
                    # Turn fully generated: the transcript is complete while
                    # the tail is still PLAYING (turn_complete fires at
                    # generation end). Prefetch the caller's reply under the
                    # remaining playback — a real caller formulates their
                    # answer while listening — so the audible gap shrinks
                    # from brain+TTS latency toward the persona pause.
                    agent_said = self._heard_transcript(transcript_parts, perception)
                    transcript_parts.clear()
                    reply_task = asyncio.create_task(
                        self._prepare_reply(
                            brain,
                            adapter,
                            base_profile,
                            registry,
                            lombard_effort,
                            agent_said,
                            tee,
                            clock,
                            deadline_ms,
                            trial_seed=trial_seed,
                            turn_index=turn_index,
                            humanize_kwargs=humanize_kwargs,
                        )
                    )
                # D-BACKCHANNEL: while the agent's utterance plays out (i.e.
                # before wait_for_turn resolves), maybe murmur one short
                # acknowledgment — spoken without a turn_index bump.
                if backchannel is not None:
                    bc_task = asyncio.ensure_future(
                        self._maybe_backchannel(
                            backchannel=backchannel,
                            tap=tap,
                            mic=mic,
                            adapter=adapter,
                            profile=backchannel_profile,
                            tee=tee,
                            clock=clock,
                        )
                    )
                try:
                    trigger = await policy.wait_for_turn(
                        tap, utterance_duration_ms=tap.current_utterance_ms or None
                    )
                finally:
                    if bc_task is not None:
                        await _acancel(bc_task)
                        bc_task = None
                overlap = trigger is TurnTrigger.BARGE_IN
                if clock.now_ms() >= deadline_ms:
                    return END_REASON_TIMEOUT

                if reply_task is not None:
                    brain_turn, pcm = await reply_task
                    reply_task = None
                else:
                    # Agent still silent / turn not fully drained: transcript
                    # may still be filling, so prepare sequentially as before.
                    agent_said = self._heard_transcript(transcript_parts, perception)
                    transcript_parts.clear()
                    brain_turn, pcm = await self._prepare_reply(
                        brain,
                        adapter,
                        base_profile,
                        registry,
                        lombard_effort,
                        agent_said,
                        tee,
                        clock,
                        deadline_ms,
                        trial_seed=trial_seed,
                        turn_index=turn_index,
                        humanize_kwargs=humanize_kwargs,
                    )
        finally:
            leg.stop()
            for task in (drain_task, reply_task):
                if task is None:
                    continue
                if not task.done():
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
                elif not task.cancelled():
                    task.exception()  # retrieve, or asyncio logs it at GC
            # A prepared-but-unspoken streamed utterance still owns a fill
            # task (current turn, or inside a completed prefetch result).
            await self._drain_stream_cleanup(pcm)
            if reply_task is not None and reply_task.done() and not reply_task.cancelled():
                if reply_task.exception() is None:
                    await self._drain_stream_cleanup(reply_task.result()[1])

    async def _drain_stream_cleanup(self, utterance: Any) -> None:
        """Close a prepared-but-unspoken streamed utterance (idempotent)."""
        if isinstance(utterance, StreamedUtterance):
            await utterance.aclose()

    @staticmethod
    def _heard_transcript(transcript_parts: list[str], perception: PerceptionFilter | None) -> str:
        """Agent transcript as the CALLER heard it (D-MISHEAR).

        The raw output transcription is what the model said; when a noise
        condition is active the simulated caller mishears parts of it, so
        only the degraded text reaches the brain. Intent-truth events
        (``user_speech``) are emitted from brain text and stay untouched.
        """
        agent_said = "".join(transcript_parts)
        return agent_said if perception is None else perception.degrade(agent_said)

    async def _maybe_backchannel(
        self,
        *,
        backchannel: Any,
        tap: AgentPlayoutTap,
        mic: MicStream,
        adapter: TtsAdapter,
        profile: Any,
        tee: TeeSink,
        clock: Clock,
    ) -> None:
        """Speak at most ONE backchannel during the agent's playout (D-BACKCHANNEL).

        Fired while ``policy.wait_for_turn`` waits; never bumps
        ``turn_index``, never flushes the agent playout (no barge-in), and
        any failure is swallowed so a murmur can't kill a trial.
        """
        token = backchannel.maybe()
        if not token or not tap.is_playing:
            return
        try:
            pcm = await adapter.synthesize(token, profile)
            if pcm:
                # No turn_index: a backchannel is not a conversational turn.
                await mic.speak(pcm)
                tee.emit(
                    "user_backchannel",
                    clock.now_ms(),
                    speaker="user",
                    text=token,
                    turn_hint=tap.last_turn_hint,
                )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 — a murmur must never fail a trial
            pass

    async def _prepare_reply(
        self,
        brain: SimulatorBrain,
        adapter: TtsAdapter,
        base_profile: Any,
        registry: VoiceRegistry,
        lombard_effort: str | None,
        agent_said: str,
        tee: TeeSink,
        clock: Clock,
        deadline_ms: float,
        *,
        trial_seed: int = 0,
        turn_index: int = 0,
        humanize_kwargs: dict[str, Any] | None = None,
    ) -> tuple[Any, bytes | StreamedUtterance]:
        """Brain call + synthesis for the caller's next utterance.

        Kept as one unit so the loop can run it EITHER sequentially (agent
        silent, transcript still filling) OR prefetched concurrently with the
        tail of agent playback (turn fully generated). ``end_call`` turns are
        never synthesized — the loop returns before speaking them.

        B1 (v0.10): the voice variant rotates PER TURN —
        ``registry.variant_for_trial(base_profile, trial_seed * 1000 +
        turn_index)`` — so repeated synthesis does not reset into one
        identical style prefix. Same (base, seed) ⇒ same variant; different
        turns differ.

        §11.2 Lombard effort composes AFTER the variant selection, so the
        loud-place instruction survives every paraphrase.

        D-DISFLUENCY: the synthesized (speak-only) text passes through
        ``disfluency.humanize`` with an RNG seeded per ``(trial_seed,
        turn_index)``, so fillers/false starts are deterministic per trial +
        turn; F1 scales the dose via ``humanize_kwargs``. The emitted
        ``user_speech`` event keeps the ORIGINAL brain text — humanization
        changes delivery, never intent.

        Adapters that expose ``synthesize_stream`` (Gemini-TTS) return a
        :class:`StreamedUtterance`: synthesis starts NOW, buffers under the
        remaining agent playback, and MicStream starts the uplink after its
        safety prefill instead of after full synthesis.
        """
        brain_turn = await self._brain_call(brain, agent_said, tee, clock, deadline_ms)
        if not brain_turn.text or brain_turn.end_call:
            return brain_turn, b""
        # turn_index here is the 0-based prepare ordinal; both the prefetch
        # and sequential paths call this BEFORE the utterance's own
        # turn_index increment, so seed AND variant are path-independent.
        profile_turn = registry.variant_for_trial(base_profile, trial_seed * 1000 + turn_index)
        profile_turn = _with_lombard_effort(profile_turn, lombard_effort)
        spoken_text = brain_turn.text
        if humanize is not None:
            spoken_text = humanize(
                spoken_text,
                random.Random(f"disfluent:{trial_seed}:{turn_index}"),
                **(humanize_kwargs or {}),
            )
        stream_fn = getattr(adapter, "synthesize_stream", None)
        if stream_fn is not None:
            return brain_turn, StreamedUtterance(stream_fn(spoken_text, profile_turn))
        return brain_turn, await adapter.synthesize(spoken_text, profile_turn)

    async def _drain_agent_response(
        self,
        leg: AgentLeg,
        tap: AgentPlayoutTap,
        pending: asyncio.Task[bool] | None,
        fed_before: int,
        clock: Clock,
        deadline_ms: float,
        silence_timeout_ms: float = AGENT_SILENCE_TIMEOUT_MS_DEFAULT,
    ) -> asyncio.Task[bool] | None:
        """Drain model turns until one produced audio, or the budget expires.

        Returns a still-pending drain task (agent silent so far — it is NOT
        cancelled, so a real session's receive generator survives to the next
        loop iteration) or None once audio arrived / the leg stopped.
        """
        task = pending if pending is not None and not pending.done() else None
        while True:
            if tap.total_fed_bytes > fed_before:
                return task  # audio arrived (possibly from a pending drain)
            if task is None:
                task = asyncio.ensure_future(leg.drain_turn())
            budget_ms = min(silence_timeout_ms, deadline_ms - clock.now_ms())
            if budget_ms <= 0:
                return task
            if not await _race_clock(clock, task, budget_ms):
                return task  # budget elapsed with the model still silent
            keep_receiving = task.result()  # re-raises drain failures
            task = None
            if tap.total_fed_bytes > fed_before:
                return None  # this turn carried audio: hand over to the policy
            if not keep_receiving:
                return None  # leg stopped


# ------------------------------------------------------------------- helpers


def _noise_severity(snr_db: float | None) -> float:
    """F1: map a noise SNR to interruption severity in ``[0, 1]``.

    15 dB and cleaner → 0.0, 0 dB → 1.0, linear in between; values outside
    the ramp clip to the bounds. ``None`` (no noise axis) → 0.0.
    """
    if snr_db is None:
        return 0.0
    return min(max((NOISE_SEVERITY_SNR_HIGH_DB - snr_db) / NOISE_SEVERITY_SNR_HIGH_DB, 0.0), 1.0)


def _persona_disfluency_factor(persona_id: str | None) -> float:
    """G2: ``disfluency_intensity`` multiplier from PERSONA_BEHAVIOR_PRESETS.

    Matches a preset whose id equals (or is embedded in) the persona id —
    behavior overrides like ``"persona-aggressive-impatient"`` carry the
    preset id as a literal. Returns 1.0 when no preset matches or the
    presets module has not landed mid-flight.
    """
    if not persona_id or not PERSONA_BEHAVIOR_PRESETS:
        return 1.0
    lowered = persona_id.lower()
    matches = [
        key for key in PERSONA_BEHAVIOR_PRESETS if lowered == key.lower() or key.lower() in lowered
    ]
    if not matches:
        return 1.0
    preset = PERSONA_BEHAVIOR_PRESETS[max(matches, key=len)]
    value = (
        preset.get("disfluency_intensity")
        if isinstance(preset, dict)
        else getattr(preset, "disfluency_intensity", None)
    )
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 1.0


def _with_lombard_effort(profile: Any, effort: str | None) -> Any:
    """Append the §11.2 Lombard vocal-effort instruction to a profile's style.

    Composes AFTER B1 variant selection; profiles without a style prompt get
    the effort as their prompt. ``effort=None`` is a pass-through.
    """
    if effort is None:
        return profile
    style = f"{profile.style_prompt}. {effort}" if profile.style_prompt else effort
    return dataclasses.replace(profile, style_prompt=style)


#: persona trait fields and their recognized literals, scanned (in order) in
#: a behavior-override id. "impatient" is checked before "patient" because
#: the latter is a substring of the former.
_BEHAVIOR_TRAITS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("patience", ("impatient", "patient")),
    ("verbosity", ("terse", "chatty")),
    ("tech_savviness", ("tech-savvy", "confused")),
    ("formality", ("formal", "casual")),
)


def _persona_from_behavior(behavior: str) -> Persona:
    """§11.4 behavioral axis: a persona_id override → a Persona.

    The override is a persona *id*; trait literals embedded in it (e.g.
    ``"impatient"``, ``"persona-chatty-confused"``) are lifted into the
    matching Persona fields so the brain prompt, turn-policy gaps and TTS
    style mapping all react — persona swaps change behavior with acoustics
    otherwise held fixed.
    """
    lowered = behavior.lower()
    traits: dict[str, Any] = {}
    for field_name, literals in _BEHAVIOR_TRAITS:
        for literal in literals:
            if literal in lowered:
                traits[field_name] = literal
                break
    return Persona(persona_id=behavior, **traits)


def _barge_in_hook(
    barge_in: BargeInSpec | None, trial_seed: int
) -> Callable[[], float | None] | None:
    """Arm the TurnPolicy barge-in slot from a §11.4 BargeInSpec.

    Per-trial seeded RNG (trial seed, so trial k of a condition draws its
    own reproducible sequence): each eligible agent turn interrupts with
    probability ``prob`` at a uniform fraction in [min_frac, max_frac] of
    the turn's playout; returns None for non-interrupted turns.
    """
    if barge_in is None or barge_in.prob <= 0.0:
        return None
    rng = random.Random(f"barge-in:{trial_seed}")
    interruptions = 0

    def hook() -> float | None:
        nonlocal interruptions
        if barge_in.max_per_call is not None and interruptions >= barge_in.max_per_call:
            return None
        if rng.random() < barge_in.prob:
            interruptions += 1
            return rng.uniform(barge_in.min_frac, barge_in.max_frac)
        return None

    return hook


def _maybe_spontaneous_fraction(policy: Any, utterance_duration_ms: float) -> float | None:
    """Consult the W3-extended policy's spontaneous barge-in slot.

    Returns the drawn fraction, or None when the policy predates the slot
    (mid-flight integration tolerance) or draws no interruption this turn.
    """
    draw = getattr(policy, "maybe_spontaneous_fraction", None)
    if draw is None:
        return None
    return draw(utterance_duration_ms)


def _merge_interrupt_fractions(f1: float | None, f2: float | None) -> float | None:
    """D-BARGEIN merge rule: earliest interrupt wins (min of drawn fractions)."""
    fractions = [f for f in (f1, f2) if f is not None]
    return min(fractions) if fractions else None


def _merged_barge_in_hook(
    scripted: Callable[[], float | None] | None,
    policy_source: Callable[[], Any],
    current_utterance_ms: Callable[[], float],
) -> Callable[[], float | None]:
    """TurnPolicy hook merging the scripted §11.4 slot with D-BARGEIN's
    spontaneous persona-driven slot (earliest fraction wins)."""

    def hook() -> float | None:
        f1 = scripted() if scripted is not None else None
        policy = policy_source()
        f2 = None if policy is None else _maybe_spontaneous_fraction(policy, current_utterance_ms())
        return _merge_interrupt_fractions(f1, f2)

    return hook


async def _acancel(task: asyncio.Task[Any]) -> None:
    """Cancel ``task`` and absorb its outcome (never raises)."""
    if not task.done():
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    elif not task.cancelled():
        task.exception()  # retrieve, or asyncio logs it at GC


async def _race_clock(clock: Clock, task: asyncio.Task[Any], timeout_ms: float) -> bool:
    """Wait for ``task`` up to ``timeout_ms`` on the injected clock.

    Returns True when the task finished, False on timeout (task left running).
    """
    sleeper = asyncio.ensure_future(clock.sleep_ms(timeout_ms))
    try:
        await asyncio.wait({task, sleeper}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        if not sleeper.done():
            sleeper.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await sleeper
    return task.done()


def _usage_summary(audit_path: Path, *, include_legs: bool = False) -> dict[str, Any]:
    """Sum usage globally and by evaluated-agent/simulator session leg."""

    def empty() -> dict[str, int]:
        return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "usage_rows": 0}

    legs = {
        "agent_under_test": empty(),
        "user_simulator": empty(),
    }
    for line in Path(audit_path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("type") != "usage_metadata":
            continue
        usage = row.get("usage") or {}
        role = (row.get("payload") or {}).get("role")
        leg = legs["user_simulator" if role == "user_simulator" else "agent_under_test"]
        leg["usage_rows"] += 1
        leg["input_tokens"] += int(usage.get("prompt_token_count") or 0)
        leg["output_tokens"] += int(usage.get("response_token_count") or 0)
        leg["total_tokens"] += int(usage.get("total_token_count") or 0)
    totals = {
        key: sum(leg[key] for leg in legs.values())
        for key in ("input_tokens", "output_tokens", "total_tokens", "usage_rows")
    }
    return {**totals, **({"legs": legs} if include_legs else {})}
