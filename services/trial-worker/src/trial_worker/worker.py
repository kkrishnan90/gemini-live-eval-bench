"""The trial-worker runtime: one full simulated conversation (spec §7.1).

Wires the agent leg (§7.2), the user simulator (brain + TTS + turn policy,
§7.4), the audio bus (§7.3) and the mock tool executor (§6.2) into the
per-trial sequence of §7.1:

    open recorders → connect Live session → loop [brain decides → TTS →
    perturbation chain → paced uphill audio → drain model turn(s), executing
    tool calls against the trial DB → playback clock plays agent audio →
    turn policy waits for playout end + persona gap → brain consumes the
    agent's output transcription] → brain calls end_call (or the trial hits
    its clock deadline) → finalize artifacts.

Agent-channel recording
-----------------------
``PlayoutQueue`` "plays" agent audio against the injected clock but does not
itself persist PCM, so the worker records the agent channel *as played* via
:class:`AgentPlayoutTap`: every chunk fed by the agent leg is accumulated per
utterance, and the tap writes to ``recorder.agent`` when the utterance
resolves — on a clean ``agent_speech_end`` it writes all fed bytes (by then
the utterance's audio has fully arrived and fully played), and on
``interrupted`` it writes only the ``played_ms`` worth the listener actually
heard, then pins the flush point via ``recorder.record_agent_flush()``. The
tap learns about both outcomes from :class:`TeeSink`, which wraps the
recorder's event sink so playout events simultaneously reach
``bus_events.jsonl``, the tap, and the turn policy's speech-end waiters.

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
import json
import random
from collections.abc import AsyncIterator, Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from audiobus import (
    Pacer,
    PerturbationChain,
    PlayoutQueue,
    TrialRecorder,
)
from audiobus.perturb import chain_and_directives
from audiobus.types import (
    BYTES_PER_SAMPLE,
    CHUNK_MS_DEFAULT,
    SAMPLE_RATE_AGENT,
    SAMPLE_RATE_USER,
    Clock,
    EventSink,
    WallClock,
)
from eval_mocks import MockTool, MockToolExecutor, ScenarioDB, completion_report, task_completion
from eval_schemas import AgentConfig, BargeInSpec, Persona, PerturbationSpec, Scenario

from .audit import AuditLog
from .config_builder import MODEL_ID, build_live_config
from .session import AgentLeg, LegCallbacks
from .simulator import DEFAULT_BRAIN_MODEL, SimulatorBrain, TurnPolicy, TurnTrigger
from .simulator.policy import AGENT_SILENCE_TIMEOUT_MS_DEFAULT
from .tts import TtsAdapter, VoiceRegistry, make_adapter

__all__ = ["AgentPlayoutTap", "TeeSink", "TrialResult", "TrialSpec", "TrialWorker"]

#: end_reason recorded when the trial hits its max-duration deadline.
END_REASON_TIMEOUT = "timeout"
#: end_reason when the simulator itself failed (validation gate: infra rerun).
END_REASON_SIM_ERROR = "sim_error"
#: per-call budget for simulator brain requests (wall ms); one retry granted.
BRAIN_CALL_TIMEOUT_MS = 45_000.0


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
    ``agent_speech_end`` / ``interrupted`` to write the agent WAV) and (b)
    awaitable speech-end waiters, which is exactly the ``AgentPlayout``
    protocol hole the turn policy asks the Phase-4.4 wiring to fill.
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
    """PlayoutQueue wrapper: records the agent channel *as played*.

    Implements the agent leg's ``PlayoutLike`` (feed / mark / flush pass
    through to the queue) and the turn policy's ``AgentPlayout`` protocol
    (``is_playing`` + ``wait_agent_speech_end``). Fed bytes are tracked per
    utterance; the TeeSink hooks below write the played portion to the
    recorder when the utterance ends (see module docstring).
    """

    def __init__(self, queue: PlayoutQueue, tee: TeeSink, recorder: TrialRecorder) -> None:
        self._queue = queue
        self._tee = tee
        self._recorder = recorder
        self._fed = bytearray()  # current utterance's bytes, in feed order
        self.total_fed_bytes = 0  # trial-lifetime counter (drain progress signal)
        self._utterance_start_ms: float | None = None
        tee.on("agent_speech_start", self._on_speech_start)
        tee.on("agent_speech_end", self._on_speech_end)
        tee.on("interrupted", self._on_interrupted)

    # -- PlayoutLike (driven by the agent leg) --------------------------------

    def feed(self, chunk: bytes, *, turn_hint: Any = None) -> None:
        self._fed.extend(chunk)
        self.total_fed_bytes += len(chunk)
        self._queue.feed(chunk, turn_hint=turn_hint)

    def mark_turn_audio_complete(self) -> None:
        self._queue.mark_turn_audio_complete()

    def flush(self) -> dict[str, float] | None:
        return self._queue.flush()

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

    # -- recording hooks (driven by the tee) -----------------------------------

    def _on_speech_start(self, fields: dict[str, Any]) -> None:
        self._utterance_start_ms = float(fields.get("timestamp_ms", self._recorder.clock.now_ms()))

    def _on_speech_end(self, _fields: dict[str, Any]) -> None:
        # Clean end: the turn's audio fully arrived and fully played.
        self._recorder.record_agent(bytes(self._fed), start_ms=self._utterance_start_ms)
        self._fed.clear()
        self._utterance_start_ms = None

    def _on_interrupted(self, fields: dict[str, Any]) -> None:
        # Barge-in / forced flush: persist only what the listener heard.
        played_ms = float(fields.get("played_ms", 0.0))
        frames = round(played_ms * SAMPLE_RATE_AGENT / 1000.0)
        n = min(len(self._fed), frames * BYTES_PER_SAMPLE)
        n -= n % BYTES_PER_SAMPLE
        self._recorder.record_agent(bytes(self._fed[:n]), start_ms=self._utterance_start_ms)
        self._recorder.record_agent_flush()
        self._fed.clear()
        self._utterance_start_ms = None


# ----------------------------------------------------------- silence keeper


class SilenceKeeper:
    """Continuous-uplink guard: streams silence whenever the pacer is idle.

    Gemini's server-side VAD detects end-of-speech from the *ongoing* audio
    stream — a real microphone never stops sending frames. If the uplink goes
    quiet after an utterance, end-of-speech is never detected, the model
    never replies, and the server eventually closes the socket (observed
    live: ``interrupted`` with no audio, then WS close 1000). The keeper
    therefore sends chain-transformed silence chunks at real-time rate
    between utterances (and through the agent's own speech, exactly like a
    live microphone). Routing silence through the perturbation chain is
    deliberate: §11.2 noise beds must ride through user silence.
    """

    def __init__(
        self,
        clock: Clock,
        send: Callable[[bytes], Any],
        chain: PerturbationChain,
        chunk_ms: int = CHUNK_MS_DEFAULT,
    ) -> None:
        self._clock = clock
        self._send = send
        self._chain = chain
        self._chunk = b"\x00" * int(SAMPLE_RATE_USER * chunk_ms / 1000) * BYTES_PER_SAMPLE
        self._chunk_ms = chunk_ms
        self._paused = asyncio.Event()  # set = running, cleared = paused
        self._paused.set()
        self._stopped = False
        self._task: asyncio.Task[None] | None = None

    def start(self) -> asyncio.Task[None]:
        self._task = asyncio.ensure_future(self._run())
        return self._task

    def pause(self) -> None:
        """Silence off while the pacer streams a real utterance."""
        self._paused.clear()

    def resume(self) -> None:
        self._paused.set()

    async def aclose(self) -> None:
        self._stopped = True
        self._paused.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task

    async def _run(self) -> None:
        while not self._stopped:
            await self._paused.wait()
            if self._stopped:
                return
            try:
                await self._send(self._chain.transform(self._chunk))
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 — silence is best-effort:
                # the session may be mid-reconnect (or already closed at
                # trial end); dropping keeper chunks there is harmless.
                pass
            await self._clock.sleep_ms(self._chunk_ms)


# --------------------------------------------------------------------- worker


class StreamedUtterance:
    """Eagerly-buffered streaming-synthesis handle for one caller utterance.

    Construction starts pulling TTS blocks immediately, so when the reply is
    prefetched, synthesis runs under the tail of agent playback; the pacer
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

        # 1-2. Trial DB + executor; recorders, audit log, perturbation chain.
        # Non-chain axes come back as directives (spec §11): accent = TTS
        # voice profile, behavior = persona override, barge-in = policy hook.
        chain, directives = chain_and_directives(spec.perturbation)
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
        recorder = TrialRecorder(artifacts_dir, clock)
        audit = AuditLog(artifacts_dir / "audit_log.jsonl", clock)

        # 3. Playout queue -> tee sink -> recorder; agent WAV via the tap.
        tee = TeeSink(recorder.events)
        queue = PlayoutQueue(clock, tee)
        tap = AgentPlayoutTap(queue, tee, recorder)

        # 4. Agent leg: config under test + executor/transcript callbacks.
        transcript_parts: list[str] = []
        call_seq = iter(range(1_000_000))

        async def on_tool_call(call: Any) -> dict[str, Any]:
            call_id = call.id or f"call-{next(call_seq)}"
            return await executor.execute(call_id, call.name, dict(call.args or {}))

        callbacks = LegCallbacks(
            on_tool_call=on_tool_call,
            on_tool_call_cancellation=executor.cancel,
            on_output_transcription=lambda text, _finished: transcript_parts.append(text),
        )
        leg = AgentLeg(MODEL_ID, build_live_config(spec.agent_config), clock, audit, tap, callbacks)

        # 5. Simulator: brain + voice + pacer + turn policy.
        brain = SimulatorBrain(genai_client, spec.scenario, persona, model_id=spec.brain_model_id)
        registry = VoiceRegistry()
        # Voice precedence: explicit spec override > §11.1 accent directive
        # > persona-derived default.
        if spec.tts_profile_name:
            profile = registry.get(spec.tts_profile_name)
        elif directives.accent_profile:
            profile = registry.get(directives.accent_profile)
        else:
            profile = registry.for_persona(persona)
        adapter = tts_adapter or make_adapter(
            profile, genai_client=genai_client, tts_client=tts_client
        )

        async def send_uphill(chunk: bytes) -> None:
            # Post-chain chunk: exactly what the model hears -> user WAV + leg.
            # A JitterStage holding back a chunk yields an empty transform
            # result: nothing to send (the held audio rides the next chunk).
            if not chunk:
                return
            await leg.send_audio(chunk)
            recorder.record_user(chunk)

        pacer = Pacer(clock, tee, send=send_uphill, chain=chain)
        policy = TurnPolicy(
            clock,
            spec.seed,
            persona=persona,
            barge_in_hook=_barge_in_hook(directives.barge_in, spec.seed),
        )
        # Continuous uplink: silence between utterances (see SilenceKeeper).
        # Sends via send_uphill so the user WAV stays timeline-aligned with
        # what the model actually heard. Chain applied inside the keeper.
        keeper = SilenceKeeper(clock, send_uphill, chain)

        # 6. Conversation loop (wall-time backstop; clock is primary).
        deadline_ms = clock.now_ms() + spec.max_duration_ms
        backstop_s = spec.max_duration_ms / 1000.0 + 60.0
        end_reason = END_REASON_TIMEOUT
        queue.start()
        try:
            try:
                async with asyncio.timeout(backstop_s), leg.connect(live_client):
                    keeper.start()
                    end_reason = await self._converse(
                        keeper=keeper,
                        brain=brain,
                        adapter=adapter,
                        profile=profile,
                        pacer=pacer,
                        policy=policy,
                        leg=leg,
                        tap=tap,
                        tee=tee,
                        clock=clock,
                        deadline_ms=deadline_ms,
                        transcript_parts=transcript_parts,
                    )
            except TimeoutError:
                end_reason = END_REASON_TIMEOUT
        finally:
            # If the deadline cut an utterance mid-play, persist the heard
            # part and pin a flush marker before closing the WAV.
            if queue.is_playing or queue.depth_ms > 0:
                queue.flush()
            await keeper.aclose()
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
        result = TrialResult(
            trial_id=spec.trial_id,
            end_reason=end_reason,
            task_completion=task_completion(db, spec.scenario.ground_truth_db),
            usage=_usage_summary(audit.path),
            artifacts=artifacts,
            resumed=leg.resumed,
            tool_validity=executor.validity_summary(),
        )
        result_path.write_text(
            json.dumps(dataclasses.asdict(result), indent=2) + "\n", encoding="utf-8"
        )
        return result

    # ------------------------------------------------------------ conversation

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
        live: turn-2 brain call never returned while the keeper held the
        session open until the trial deadline). Timings are emitted as bus
        events so stalls are visible in artifacts.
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
        keeper: SilenceKeeper,
        brain: SimulatorBrain,
        adapter: TtsAdapter,
        profile: Any,
        pacer: Pacer,
        policy: TurnPolicy,
        leg: AgentLeg,
        tap: AgentPlayoutTap,
        tee: TeeSink,
        clock: Clock,
        deadline_ms: float,
        transcript_parts: list[str],
    ) -> str:
        """§7.1 loop body. Returns the end_reason."""
        try:
            return await self._converse_inner(
                brain=brain,
                adapter=adapter,
                profile=profile,
                pacer=pacer,
                policy=policy,
                leg=leg,
                tap=tap,
                tee=tee,
                clock=clock,
                deadline_ms=deadline_ms,
                transcript_parts=transcript_parts,
                keeper=keeper,
            )
        except TimeoutError:
            # _converse_inner's own finally already stopped the leg and
            # cancelled any pending drain task.
            return END_REASON_TIMEOUT if clock.now_ms() >= deadline_ms else END_REASON_SIM_ERROR

    async def _converse_inner(
        self,
        *,
        keeper: SilenceKeeper,
        brain: SimulatorBrain,
        adapter: TtsAdapter,
        profile: Any,
        pacer: Pacer,
        policy: TurnPolicy,
        leg: AgentLeg,
        tap: AgentPlayoutTap,
        tee: TeeSink,
        clock: Clock,
        deadline_ms: float,
        transcript_parts: list[str],
    ) -> str:
        drain_task: asyncio.Task[bool] | None = None
        reply_task: asyncio.Task[tuple[Any, bytes | StreamedUtterance]] | None = None
        pcm: bytes | StreamedUtterance = b""
        turn_index = 0
        try:
            # Simulator opens (spec: agent speaks first only when its system
            # instruction prompts a greeting; the bench default is user-first).
            brain_turn, pcm = await self._prepare_reply(
                brain, adapter, profile, "", tee, clock, deadline_ms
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
                    keeper.pause()
                    try:
                        if isinstance(pcm, StreamedUtterance):
                            await pacer.pace_stream(pcm, turn_index=turn_index)
                        else:
                            await pacer.pace(pcm, turn_index=turn_index)
                    finally:
                        keeper.resume()
                        await self._drain_stream_cleanup(pcm)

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
                    agent_said = "".join(transcript_parts)
                    transcript_parts.clear()
                    reply_task = asyncio.create_task(
                        self._prepare_reply(
                            brain, adapter, profile, agent_said, tee, clock, deadline_ms
                        )
                    )
                trigger = await policy.wait_for_turn(
                    tap, utterance_duration_ms=tap.current_utterance_ms or None
                )
                if trigger is TurnTrigger.BARGE_IN:
                    # §11.4 scripted interruption: cut playout NOW. flush()
                    # emits `interrupted` (played/unplayed) and the tap
                    # persists exactly what the caller heard; the loop then
                    # proceeds straight to the next user utterance — no
                    # persona gap (the policy already skipped it). In-flight
                    # tool calls ride the existing cancellation path when
                    # the server reacts to the overlapping audio.
                    tap.flush()
                if clock.now_ms() >= deadline_ms:
                    return END_REASON_TIMEOUT

                if reply_task is not None:
                    brain_turn, pcm = await reply_task
                    reply_task = None
                else:
                    # Agent still silent / turn not fully drained: transcript
                    # may still be filling, so prepare sequentially as before.
                    agent_said = "".join(transcript_parts)
                    transcript_parts.clear()
                    brain_turn, pcm = await self._prepare_reply(
                        brain, adapter, profile, agent_said, tee, clock, deadline_ms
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

    async def _prepare_reply(
        self,
        brain: SimulatorBrain,
        adapter: TtsAdapter,
        profile: Any,
        agent_said: str,
        tee: TeeSink,
        clock: Clock,
        deadline_ms: float,
    ) -> tuple[Any, bytes | StreamedUtterance]:
        """Brain call + synthesis for the caller's next utterance.

        Kept as one unit so the loop can run it EITHER sequentially (agent
        silent, transcript still filling) OR prefetched concurrently with the
        tail of agent playback (turn fully generated). ``end_call`` turns are
        never synthesized — the loop returns before speaking them.

        Adapters that expose ``synthesize_stream`` (Gemini-TTS) return a
        :class:`StreamedUtterance`: synthesis starts NOW, buffers under the
        remaining agent playback, and the pacer starts the uplink after its
        safety prefill instead of after full synthesis.
        """
        brain_turn = await self._brain_call(brain, agent_said, tee, clock, deadline_ms)
        if not brain_turn.text or brain_turn.end_call:
            return brain_turn, b""
        stream_fn = getattr(adapter, "synthesize_stream", None)
        if stream_fn is not None:
            return brain_turn, StreamedUtterance(stream_fn(brain_turn.text, profile))
        return brain_turn, await adapter.synthesize(brain_turn.text, profile)

    async def _drain_agent_response(
        self,
        leg: AgentLeg,
        tap: AgentPlayoutTap,
        pending: asyncio.Task[bool] | None,
        fed_before: int,
        clock: Clock,
        deadline_ms: float,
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
            budget_ms = min(AGENT_SILENCE_TIMEOUT_MS_DEFAULT, deadline_ms - clock.now_ms())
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

    def hook() -> float | None:
        if rng.random() < barge_in.prob:
            return rng.uniform(barge_in.min_frac, barge_in.max_frac)
        return None

    return hook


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


def _usage_summary(audit_path: Path) -> dict[str, Any]:
    """Sum every persisted ``usage_metadata`` row (spec §7.2: persist all)."""
    input_tokens = output_tokens = total_tokens = rows = 0
    for line in Path(audit_path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("type") != "usage_metadata":
            continue
        usage = row.get("usage") or {}
        rows += 1
        input_tokens += int(usage.get("prompt_token_count") or 0)
        output_tokens += int(usage.get("response_token_count") or 0)
        total_tokens += int(usage.get("total_token_count") or 0)
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "usage_rows": rows,
    }
