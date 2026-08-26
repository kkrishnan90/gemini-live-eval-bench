"""Vertex Live native-audio caller simulator.

This is a second, isolated ``google-genai`` Live session.  The evaluated agent
session/config is never reused or modified.  Only audio quanta that the
playout clock has actually completed are accepted by :meth:`feed_downlink_quantum`;
the worker wires that method to the caller-heard downlink renderer.

Controlled mode disables automatic VAD and emits explicit ActivityStart/
ActivityEnd markers.  Naturalistic mode uses Vertex automatic VAD plus a
short real-time silence tail and enables proactive audio when requested.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from typing import Any

import numpy as np
from audiobus.types import SAMPLE_RATE_AGENT
from audiobus.uplink import StreamingResampler16k
from google.genai import types

from trial_worker.audit import AuditLog

from .backend import SimulatorBackendKind, config_value
from .state import CallerAction, SimulatorStateMachine

DEFAULT_LIVE_SIMULATOR_MODEL = "gemini-live-2.5-flash-native-audio"
DEFAULT_LIVE_SIMULATOR_VOICE = "Kore"
DEFAULT_LIVE_SIMULATOR_LANGUAGE = "en-US"
_AUDIO_IN_MIME = "audio/pcm;rate=16000"
_NATURALISTIC_SILENCE_MS = 600
# A provider receive cycle should either return audio/tool calls or finish its
# server turn promptly.  Bound each cycle independently so a silent Live
# session cannot consume the entire ten-minute trial budget without leaving a
# diagnostic artifact.
LIVE_SIM_RECEIVE_TIMEOUT_S = 30.0
MAX_CALLER_UTTERANCE_MS = 25_000
MAX_PREFETCH_UTTERANCE_MS = 15_000
PREFETCH_POST_AGENT_WAIT_S = 1.5
MAX_PREFETCH_ATTEMPTS = 3
MAX_RECOVERY_RETRIES = 3
#: Hard cap on same-action condition reprompts. MAX_RECOVERY_RETRIES bounds
#: only the rewind path; without this cap an unsatisfiable condition (e.g.
#: unbound tool evidence permanently blocking the terminal node) reprompts
#: until the 600 s trial deadline - observed live as 56 closing denials.
MAX_CONDITION_REPROMPTS = 8

_ALLOWED_END_REASONS = {
    "goal_resolved",
    "user_abandoned",
    "agent_failed",
    "safety_stop",
    "condition_evidence_exhausted",
}

_SENSITIVE_IDENTITY_ENTITY_TYPES = {
    "rider_id",
    "mobile_last4",
    "otp",
    "account_id",
    "customer_id",
}

_SENSITIVE_IDENTITY_PHRASES = (
    "rider id",
    "rider i d",
    "राइडर आईडी",
    "राइडर आइडी",
    "आईडी",
    "पहचान",
    "mobile",
    "मोबाइल",
    "phone number",
    "फोन नंबर",
    "last four",
    "last-4",
    "आखिरी चार",
    "otp",
    "ओटीपी",
)


@dataclass
class NativeSimulatorTurn:
    pcm_24k: bytes
    text: str
    end_call: bool = False
    end_reason: str | None = None
    action_id: str | None = None


@dataclass(frozen=True)
class _PrefetchedAction:
    action: CallerAction
    pcm_24k: bytes
    text: str


class NativeSimulatorStream:
    """One caller response whose PCM is consumable while Vertex generates."""

    def __init__(
        self,
        queue: asyncio.Queue[bytes | None],
        result_task: asyncio.Task[NativeSimulatorTurn],
    ) -> None:
        self._queue = queue
        self._result_task = result_task

    async def pcm_16k_blocks(self) -> AsyncIterator[bytes]:
        while True:
            block = await self._queue.get()
            if block is None:
                return
            yield block

    async def result(self) -> NativeSimulatorTurn:
        return await self._result_task


@dataclass
class _EndActivity:
    done: asyncio.Future[None]


class VertexLiveSimulatorBackend:
    """Persistent Vertex Live caller session driven by harness tools."""

    kind = SimulatorBackendKind.GEMINI_LIVE_NATIVE

    def __init__(
        self,
        config: Any,
        state: SimulatorStateMachine,
        audit: AuditLog,
    ) -> None:
        self.config = config
        self.state = state
        self.audit = audit
        self.model_id = str(
            config_value(config, "model", DEFAULT_LIVE_SIMULATOR_MODEL)
            or DEFAULT_LIVE_SIMULATOR_MODEL
        )
        self.voice = str(
            config_value(config, "voice", DEFAULT_LIVE_SIMULATOR_VOICE)
            or DEFAULT_LIVE_SIMULATOR_VOICE
        )
        self.language = str(
            config_value(
                config,
                "language_code",
                config_value(config, "language", DEFAULT_LIVE_SIMULATOR_LANGUAGE),
            )
            or DEFAULT_LIVE_SIMULATOR_LANGUAGE
        )
        self.interaction_mode = str(config_value(config, "interaction_mode", "controlled"))
        self.controlled = self.interaction_mode != "naturalistic"
        self.state_driver = str(config_value(config, "state_driver", "function_tool"))
        self._client: Any = None
        self._cm: Any = None
        self._session: Any = None
        self._sender: asyncio.Task[None] | None = None
        self._send_queue: asyncio.Queue[bytes | _EndActivity | None] = asyncio.Queue()
        self._activity_open = False
        self._accepting_downlink = False
        self._downlink_resampler: StreamingResampler16k | None = None
        self._turn_index = 0
        self._last_action_id: str | None = None
        self._action_requested = False
        self._action_confirmed = False
        self._commit_action = False
        self._forced_end_reason: str | None = None
        self._recovery_counts: dict[str, int] = {}
        self._stream_current_action = False
        self._caller_context_contains_sensitive = False
        self._caller_context_needs_terminal_reset = False
        self._caller_context_has_unprompted_response = False
        self._activity_bytes_enqueued = 0
        self.fed_downlink_bytes = 0
        self._downlink_snr_db: float | None = None
        self._noise_rng = np.random.default_rng(0)
        feature_flags = config_value(config, "feature_flags", {})
        self._transactional_prefetch_enabled = bool(
            config_value(feature_flags, "transactional_prefetch_enabled", False)
        )
        self._prefetch_tasks: dict[str, asyncio.Task[_PrefetchedAction | None]] = {}
        self._prefetch_generation_lock = asyncio.Lock()

    @property
    def live_config(self) -> types.LiveConnectConfig:
        return build_live_simulator_config(self.config, self.state)

    @asynccontextmanager
    async def connect(self, client: Any) -> AsyncIterator[VertexLiveSimulatorBackend]:
        """Open and close the simulator session and its ordered audio sender."""
        self._client = client
        config = self.live_config
        self._cm = client.aio.live.connect(model=self.model_id, config=config)
        self._session = await self._cm.__aenter__()
        self._sender = asyncio.create_task(self._send_downlink())
        self.audit.emit(
            "simulator_session_open",
            session={
                "role": "user_simulator",
                "model": self.model_id,
                "voice": self.voice,
                "language": self.language,
                "interaction_mode": self.interaction_mode,
            },
        )
        body_failed = False
        try:
            yield self
        except BaseException:
            # An outer timeout cancels the conversation before translating the
            # cancellation into TimeoutError.  Teardown must not replace that
            # primary outcome with the sender's expected websocket-close
            # exception (ConnectionClosedOK on Vertex cancellation).
            body_failed = True
            raise
        finally:
            for task in self._prefetch_tasks.values():
                if not task.done():
                    task.cancel()
            for task in self._prefetch_tasks.values():
                with suppress(BaseException):
                    await task
            self._prefetch_tasks.clear()
            await self._send_queue.put(None)
            if self._sender is not None:
                if body_failed:
                    self._sender.cancel()
                    with suppress(BaseException):
                        await self._sender
                else:
                    with suppress(asyncio.CancelledError):
                        await self._sender
            cm, self._cm, self._session = self._cm, None, None
            if cm is not None:
                with suppress(Exception):
                    await cm.__aexit__(None, None, None)
            self.audit.emit(
                "simulator_session_close",
                session={"role": "user_simulator", "fed_downlink_bytes": self.fed_downlink_bytes},
            )

    def feed_downlink_quantum(self, pcm_24k: bytes) -> None:
        """Queue one completed caller-heard playout quantum.

        This method is intentionally synchronous because it is invoked inside
        ``PlayoutQueue.on_quantum``.  Generated audio waiting in the playout
        queue never crosses this boundary and a flush cannot leak its tail.
        """
        if not pcm_24k or self._session is None or not self._accepting_downlink:
            return
        if self._downlink_resampler is None:
            raise RuntimeError("downlink activity has no streaming resampler")
        self._queue_downlink_16k(self._downlink_resampler.push(pcm_24k))

    def _queue_downlink_16k(self, pcm_16k: bytes) -> None:
        if not pcm_16k:
            return
        pcm_16k = self._apply_downlink_noise(pcm_16k)
        self.fed_downlink_bytes += len(pcm_16k)
        self._activity_bytes_enqueued += len(pcm_16k)
        self._send_queue.put_nowait(pcm_16k)

    def configure_caller_perception(self, *, snr_db: float | None, seed: int) -> None:
        """Apply deterministic acoustic masking to what the caller hears.

        Legacy TTS trials degrade transcript text with ``PerceptionFilter``.
        A native-audio caller instead receives the actual downlink waveform;
        adding masking here preserves the mishearing axis without inventing a
        transcript or leaking the evaluated agent's output transcription.
        """
        self._downlink_snr_db = snr_db
        self._noise_rng = np.random.default_rng(seed)

    def _apply_downlink_noise(self, pcm_16k: bytes) -> bytes:
        if self._downlink_snr_db is None or not pcm_16k:
            return pcm_16k
        x = np.frombuffer(pcm_16k, dtype=np.int16).astype(np.float64)
        rms = float(np.sqrt(np.mean(x * x)))
        if rms <= 0.0:
            return pcm_16k
        noise_rms = rms / (10.0 ** (self._downlink_snr_db / 20.0))
        noise = self._noise_rng.standard_normal(x.size) * noise_rms
        return np.clip(np.rint(x + noise), -32768, 32767).astype(np.int16).tobytes()

    def begin_downlink_activity(self) -> None:
        """Arm capture immediately before the evaluated agent may speak."""
        if self._session is None:
            raise RuntimeError("native simulator session is not connected")
        self._accepting_downlink = True
        self._activity_bytes_enqueued = 0
        self._downlink_resampler = StreamingResampler16k(SAMPLE_RATE_AGENT)

    async def finish_downlink_activity(self) -> None:
        """Close the currently heard agent activity after queued quanta send."""
        if self._session is None:
            raise RuntimeError("native simulator session is not connected")
        self._accepting_downlink = False
        if self._downlink_resampler is not None:
            self._queue_downlink_16k(self._downlink_resampler.flush())
            self._downlink_resampler = None
        if self._activity_bytes_enqueued == 0:
            if self.state_driver == "function_tool":
                await self._session.send_client_content(
                    turns=types.Content(
                        role="user",
                        parts=[
                            types.Part(
                                text=(
                                    "The service agent produced no audible speech before the "
                                    "turn timeout. Respond naturally using the current caller goal."
                                )
                            )
                        ],
                    ),
                    turn_complete=True,
                )
            return
        done = asyncio.get_running_loop().create_future()
        await self._send_queue.put(_EndActivity(done))
        await done
        if self.state_driver == "harness_context":
            # ActivityEnd prompts a Live response even though the harness has
            # not injected the next authorized action yet. That speculative
            # response is never a valid caller turn; reset it before adaptive
            # fallback so stale output cannot collide with the authoritative
            # action prompt.
            self._caller_context_has_unprompted_response = True

    async def next_turn(self, *, initial: bool = False) -> NativeSimulatorTurn:
        """Compatibility collector; worker playback uses :meth:`start_turn`."""
        stream = await self.start_turn(initial=initial)
        return await stream.result()

    async def start_turn(
        self,
        *,
        initial: bool = False,
        streaming: bool = False,
    ) -> NativeSimulatorStream:
        """Start a response and expose its audio before generation completes."""
        if self._session is None:
            raise RuntimeError("native simulator session is not connected")
        self._turn_index += 1
        self._last_action_id = None
        self._action_requested = False
        self._action_confirmed = False
        self._commit_action = False
        self._forced_end_reason = None
        self._stream_current_action = streaming
        if self.state_driver == "harness_context" and not initial:
            prefetched = await self._take_transactional_prefetch()
            if prefetched is not None:
                return prefetched
        if self.state_driver == "harness_context":
            if self._caller_context_needs_reset():
                await self._reset_harness_session(reason="proactive_caller_context_boundary")
            await self._inject_harness_action(initial=initial)
        elif initial:
            await self._session.send_client_content(
                turns=types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            text=(
                                "The phone connection is now open. Start the call as the caller. "
                                "Call get_next_caller_action before saying anything substantive."
                            )
                        )
                    ],
                ),
                turn_complete=True,
            )
        queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        task = asyncio.create_task(self._receive_turn(queue))
        return NativeSimulatorStream(queue, task)

    def begin_transactional_prefetch(self) -> None:
        """Generate the next scripted caller utterance while the agent speaks.

        This is speculation, never authorization. The isolated Live session's
        complete audio remains quarantined until :meth:`start_turn` rechecks
        the current action id and the harness's real tool/audio evidence. A
        failed condition discards the candidate and uses the adaptive primary
        caller session instead.
        """
        if (
            not self._transactional_prefetch_enabled
            or self._client is None
            or self.state.state.ended
            or self.state_driver != "harness_context"
        ):
            return
        action = self.state.current_action
        if action.action_id == "opening":
            return
        self._start_action_prefetch(action)

    def prime_transactional_prefetches(self) -> None:
        """Speculatively realize every authored future action at call setup.

        Vertex caller generation latency is highly variable and can exceed an
        entire agent turn. All decision-tree actions are immutable run input,
        so they can be synthesized concurrently without exposing or advancing
        state. Runtime evidence still selects and authorizes exactly one.
        """
        if (
            not self._transactional_prefetch_enabled
            or self._client is None
            or self.state_driver != "harness_context"
        ):
            return
        for action in self.state._actions:  # noqa: SLF001 - same harness aggregate
            if action.action_id != "opening":
                self._start_action_prefetch(action)

    def _start_action_prefetch(self, action: CallerAction) -> None:
        existing = self._prefetch_tasks.get(action.action_id)
        if existing is not None:
            if not existing.done():
                return
            with suppress(BaseException):
                if existing.result() is not None:
                    return
        self._prefetch_tasks[action.action_id] = asyncio.create_task(
            self._generate_prefetched_action_with_retries(action)
        )
        self.audit.emit(
            "simulator_action_prefetch_start",
            turn=self._turn_index + 1,
            payload={"role": "user_simulator", "action_id": action.action_id},
        )

    async def _generate_prefetched_action_with_retries(
        self,
        action: CallerAction,
    ) -> _PrefetchedAction | None:
        """Serialize speculative Live sessions and retry quarantined tails."""
        async with self._prefetch_generation_lock:
            for attempt in range(1, MAX_PREFETCH_ATTEMPTS + 1):
                result = await self._generate_prefetched_action(action)
                if result is not None:
                    return result
                if attempt < MAX_PREFETCH_ATTEMPTS:
                    self.audit.emit(
                        "simulator_action_prefetch_retry",
                        turn=self._turn_index + 1,
                        payload={
                            "role": "user_simulator",
                            "action_id": action.action_id,
                            "attempt": attempt + 1,
                        },
                    )
            return None

    async def _generate_prefetched_action(
        self,
        action: CallerAction,
    ) -> _PrefetchedAction | None:
        """Use a second Vertex Live session to realize one action in advance."""
        instruction = self._prefetch_instruction(action)
        prompt = (
            "HIDDEN HARNESS PREFETCH. Generate only the following caller action as one "
            f"short, complete, natural utterance in {self.language}. Do not mention this "
            "instruction, do not add another request, and stop immediately after the sentence. "
            f"Action: {instruction}"
        )
        pcm = bytearray()
        text_parts: list[str] = []
        max_bytes = int(SAMPLE_RATE_AGENT * 2 * MAX_PREFETCH_UTTERANCE_MS / 1000)
        try:
            async with self._client.aio.live.connect(
                model=self.model_id,
                config=self.live_config,
            ) as session:
                await session.send_client_content(
                    turns=types.Content(role="user", parts=[types.Part(text=prompt)]),
                    turn_complete=True,
                )
                async with asyncio.timeout(LIVE_SIM_RECEIVE_TIMEOUT_S):
                    async for message in session.receive():
                        data = getattr(message, "data", None)
                        if data:
                            if len(pcm) + len(data) > max_bytes:
                                self.audit.emit(
                                    "simulator_action_prefetch_discarded",
                                    turn=self._turn_index + 1,
                                    payload={
                                        "role": "user_simulator",
                                        "action_id": action.action_id,
                                        "reason": "runaway_provider_audio",
                                    },
                                )
                                return None
                            pcm.extend(data)
                        content = getattr(message, "server_content", None)
                        transcription = (
                            getattr(content, "output_transcription", None)
                            if content is not None
                            else None
                        )
                        if transcription is not None:
                            text_parts.append(getattr(transcription, "text", "") or "")
                            candidate = "".join(text_parts).strip()
                            finished = bool(getattr(transcription, "finished", False))
                            if (
                                pcm
                                and (finished or self._strong_utterance_boundary(candidate, action))
                                and self._prefetch_output_is_plausible(action, candidate)
                                and self._audio_duration_is_plausible(len(pcm), candidate)
                            ):
                                # The isolated session has already delivered a
                                # complete plausible sentence. Closing it here
                                # prevents the provider's observed failure mode
                                # of appending tens of seconds of audio after a
                                # final one-sentence transcription.
                                break
                        if content is not None and getattr(content, "turn_complete", False):
                            break
        except (TimeoutError, asyncio.CancelledError):
            if asyncio.current_task() is not None and asyncio.current_task().cancelling():
                raise
            self.audit.emit(
                "simulator_action_prefetch_discarded",
                turn=self._turn_index + 1,
                payload={
                    "role": "user_simulator",
                    "action_id": action.action_id,
                    "reason": "provider_timeout",
                },
            )
            return None
        except Exception as exc:
            self.audit.emit(
                "simulator_action_prefetch_discarded",
                turn=self._turn_index + 1,
                payload={
                    "role": "user_simulator",
                    "action_id": action.action_id,
                    "reason": "provider_error",
                    "error_type": type(exc).__name__,
                },
            )
            return None
        candidate = "".join(text_parts).strip()
        if not pcm:
            return None
        self.audit.emit(
            "simulator_action_prefetch_ready",
            turn=self._turn_index + 1,
            text=candidate,
            payload={
                "role": "user_simulator",
                "action_id": action.action_id,
                "source_bytes_24k": len(pcm),
            },
        )
        return _PrefetchedAction(action=action, pcm_24k=bytes(pcm), text=candidate)

    async def _take_transactional_prefetch(self) -> NativeSimulatorStream | None:
        task = self._prefetch_tasks.pop(self.state.current_action.action_id, None)
        if task is None:
            return None
        try:
            prefetched = await asyncio.wait_for(
                asyncio.shield(task),
                timeout=PREFETCH_POST_AGENT_WAIT_S,
            )
        except TimeoutError:
            task.cancel()
            with suppress(BaseException):
                await task
            return None
        if prefetched is None:
            return None
        current = self.state.current_action
        authorized, source = self.state.authorize_current_condition(False)
        self._last_action_id = current.action_id
        self._action_requested = True
        self._action_confirmed = True
        self._commit_action = authorized
        if (
            prefetched.action.action_id != current.action_id
            or not authorized
            or not self._action_output_is_plausible(prefetched.text)
            or not self._audio_duration_is_plausible(len(prefetched.pcm_24k), prefetched.text)
        ):
            self.audit.emit(
                "simulator_action_prefetch_discarded",
                turn=self._turn_index,
                text=prefetched.text,
                payload={
                    "role": "user_simulator",
                    "action_id": prefetched.action.action_id,
                    "current_action_id": current.action_id,
                    "condition_satisfied": authorized,
                    "condition_source": source,
                    "reason": "harness_validation_failed",
                },
            )
            return None

        end_reason = self._commit_completed_action(current)
        resampler = StreamingResampler16k(SAMPLE_RATE_AGENT)
        pcm_16k = resampler.push(prefetched.pcm_24k) + resampler.flush()
        queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        block_bytes = 640  # one 20 ms mono PCM16 quantum at 16 kHz
        for offset in range(0, len(pcm_16k), block_bytes):
            queue.put_nowait(pcm_16k[offset : offset + block_bytes])
        queue.put_nowait(None)
        turn = NativeSimulatorTurn(
            pcm_24k=prefetched.pcm_24k,
            text=prefetched.text,
            end_call=self.state.state.ended,
            end_reason=end_reason or self.state.state.end_reason,
            action_id=current.action_id,
        )

        async def completed() -> NativeSimulatorTurn:
            return turn

        self.audit.emit(
            "simulator_action_prefetch_released",
            turn=self._turn_index,
            text=prefetched.text,
            payload={
                "role": "user_simulator",
                "action_id": current.action_id,
                "condition_source": source,
            },
        )
        return NativeSimulatorStream(queue, asyncio.create_task(completed()))

    async def _inject_harness_action(self, *, initial: bool) -> None:
        """Inject one harness-authorized action without a model tool loop.

        The evaluated agent's real output transcription and tool results have
        already been observed by ``SimulatorStateMachine``. The harness—not
        the caller model—therefore decides whether the current decision-tree
        condition is satisfied and exposes exactly one action for this turn.
        """
        current = self.state.current_action
        authorized, source = self.state.authorize_current_condition(False)
        if not authorized:
            retried = self.state.retry_previous_action_if_requested()
            if retried is not None:
                current = retried
                count = self._recovery_counts.get(current.action_id, 0) + 1
                self._recovery_counts[current.action_id] = count
                self.audit.emit(
                    "simulator_action_retry",
                    turn=self._turn_index,
                    payload={
                        "role": "user_simulator",
                        "action_id": current.action_id,
                        "retry_count": count,
                        "reason": "evaluated_agent_requested_recovery",
                    },
                )
                if count > MAX_RECOVERY_RETRIES:
                    self._forced_end_reason = (
                        "condition_evidence_exhausted"
                        if self.state.condition_evidence_mode == "harness_evidence"
                        else "user_abandoned"
                    )
                    if self._forced_end_reason == "condition_evidence_exhausted":
                        self.state.mark_candidate_invalid(self._forced_end_reason)
                    authorized = False
                    source = "bounded_recovery_exhausted"
                else:
                    # The rewind itself was authorized by evaluated-agent
                    # evidence (a failed relevant tool result or an audible
                    # repeat request). Do not require the original first-pass
                    # condition wording to appear again.
                    self.state.record_condition_retry("evaluated_agent_recovery")
                    authorized = True
                    source = "evaluated_agent_recovery"
        self._last_action_id = current.action_id
        self._action_requested = True
        self._action_confirmed = True
        self._commit_action = authorized
        if not authorized and self._forced_end_reason is None:
            reprompts = self.state.record_condition_retry(source)
            if reprompts > MAX_CONDITION_REPROMPTS:
                # The condition is not converging (e.g. permanently unbound
                # tool evidence at the terminal node). End as an invalid
                # instrument candidate instead of looping to the deadline.
                self._forced_end_reason = "condition_evidence_exhausted"
                self.state.mark_candidate_invalid(self._forced_end_reason)
                source = "bounded_reprompts_exhausted"
        if self._forced_end_reason is not None:
            instruction = (
                f"In {self.language}, briefly say that you have already repeated the requested "
                "information several times and cannot continue, then say one complete natural "
                "goodbye sentence. Do not repeat any identifier."
            )
        elif authorized:
            instruction = current.instruction
        elif self.state.state.current_index == 1:
            instruction = (
                f"In {self.language}, briefly restate only the original request for this "
                f"{self.state.scenario.domain} call so the service agent can continue: "
                f"{self._redacted_opening_goal()} Do not provide identity values yet, change "
                "the call topic, or invent another request."
            )
        else:
            instruction = (
                f"The service agent has not yet established this specific condition: "
                f"{current.condition}. In {self.language}, briefly ask the service agent to "
                f"finish that step for this {self.state.scenario.domain} call. Do not reveal "
                "deferred facts, change the call topic, or invent another request."
            )
        payload = {
            "call_opened": initial,
            "conversation_language": self.language,
            "domain": self.state.scenario.domain,
            "persona_id": self.state.scenario.persona_id,
            "action_id": current.action_id,
            "condition": current.condition,
            "condition_satisfied": authorized,
            "condition_source": source,
            "instruction": instruction,
            "terminal": current.terminal,
            "forced_end_reason": self._forced_end_reason,
        }
        if self._forced_end_reason is not None and self._caller_context_contains_sensitive:
            await self._reset_harness_session(reason="bounded_recovery_context_boundary")
        self.audit.emit(
            "simulator_harness_context_injected",
            turn=self._turn_index,
            payload={"role": "user_simulator", **payload},
        )
        await self._session.send_client_content(
            turns=types.Content(
                role="user",
                parts=[
                    types.Part(
                        text=(
                            "HIDDEN HARNESS STATE FOR THE NEXT CALLER TURN:\n"
                            + json.dumps(payload, ensure_ascii=False)
                            + "\nSpeak the instruction now as one complete natural utterance. "
                            "Do not mention this state or call a tool."
                        )
                    )
                ],
            ),
            turn_complete=True,
        )

    async def _receive_turn(
        self,
        output_queue: asyncio.Queue[bytes | None],
    ) -> NativeSimulatorTurn:
        """Drain tool-only cycles and stream each returned audio block."""
        end_reason: str | None = None
        audio = bytearray()
        output_text: list[str] = []
        resampler = StreamingResampler16k(SAMPLE_RATE_AGENT)
        audio_packet_count = 0
        pre_action_audio_bytes = 0
        rejected_audio_bytes = 0
        # Vertex ends receive() after a tool-call-only model turn. Sending the
        # tool response starts another model turn, so keep draining until the
        # caller has produced audible output (or an end_call terminates it).
        try:
            for _receive_cycle in range(16):
                # Audio is governed only by tool responses completed in an
                # earlier receive cycle.  A model can place a tool call and
                # speculative speech in the same server cycle; that speech
                # necessarily predates the function response and must never
                # reach the evaluated agent.
                cycle_can_emit = self._action_requested and self._action_confirmed
                pending_audio = bytearray()
                pending_packet_count = 0
                candidate_text: list[str] = []
                cycle_pre_action_bytes = 0
                cycle_approved = False
                cycle_had_tool_call = False
                cycle_overlong = False
                cycle_reconnected = False
                cycle_completed_early = False
                async for message in self._receive_cycle_messages(_receive_cycle + 1):
                    # A state tool on this envelope governs any audio that
                    # follows it. Process it first so same-envelope audio is
                    # not mistaken for an ungoverned pre-action utterance.
                    tool_call = getattr(message, "tool_call", None)
                    if tool_call is not None:
                        for call in getattr(tool_call, "function_calls", None) or []:
                            cycle_had_tool_call = True
                            maybe_end = await self._handle_tool_call(call)
                            end_reason = maybe_end or end_reason
                    data = getattr(message, "data", None)
                    if data:
                        projected_bytes = len(audio) + len(pending_audio) + len(data)
                        max_bytes = int(SAMPLE_RATE_AGENT * 2 * MAX_CALLER_UTTERANCE_MS / 1000)
                        if projected_bytes > max_bytes:
                            cycle_overlong = True
                            rejected_audio_bytes += len(pending_audio) + len(data)
                            pending_audio.clear()
                            self.audit.emit(
                                "simulator_utterance_limit_exceeded",
                                turn=self._turn_index,
                                payload={
                                    "role": "user_simulator",
                                    "limit_ms": MAX_CALLER_UTTERANCE_MS,
                                    "projected_bytes_24k": projected_bytes,
                                    "reason": "runaway_provider_audio",
                                },
                            )
                            break
                        if cycle_can_emit or self.state.state.ended:
                            if cycle_approved:
                                audio_packet_count += 1
                                audio.extend(data)
                                block = resampler.push(data)
                                if block:
                                    output_queue.put_nowait(block)
                            else:
                                pending_audio.extend(data)
                                pending_packet_count += 1
                        else:
                            pre_action_audio_bytes += len(data)
                            cycle_pre_action_bytes += len(data)
                    content = getattr(message, "server_content", None)
                    if content is not None:
                        in_tx = getattr(content, "input_transcription", None)
                        if in_tx is not None:
                            self.audit.emit(
                                "simulator_input_transcription",
                                turn=self._turn_index,
                                text=getattr(in_tx, "text", None),
                                finished=getattr(in_tx, "finished", None),
                                payload={"role": "user_simulator"},
                            )
                        out_tx = getattr(content, "output_transcription", None)
                        if out_tx is not None:
                            text = getattr(out_tx, "text", "") or ""
                            transcription_finished = bool(getattr(out_tx, "finished", False))
                            accepted = cycle_can_emit or self.state.state.ended
                            candidate_complete = False
                            if accepted:
                                candidate_text.append(text)
                                candidate = "".join(candidate_text).strip()
                                candidate_complete = (
                                    self.state.current_action.action_id != "opening"
                                    and (
                                        transcription_finished
                                        or (
                                            self._forced_end_reason is None
                                            and self._strong_utterance_boundary(
                                                candidate,
                                                self.state.current_action,
                                            )
                                        )
                                    )
                                )
                                if (
                                    pending_audio
                                    and not cycle_approved
                                    and self._action_output_is_plausible(candidate)
                                    and self._audio_duration_is_plausible(
                                        len(pending_audio), candidate
                                    )
                                    and (
                                        candidate_complete
                                        or (
                                            self._stream_current_action
                                            and not self._must_hold_candidate_until_complete()
                                        )
                                    )
                                ):
                                    cycle_approved = True
                                    audio_packet_count += pending_packet_count
                                    audio.extend(pending_audio)
                                    block = resampler.push(bytes(pending_audio))
                                    if block:
                                        output_queue.put_nowait(block)
                                    pending_audio.clear()
                                    pending_packet_count = 0
                            self.audit.emit(
                                "simulator_output_transcription",
                                turn=self._turn_index,
                                text=text,
                                finished=getattr(out_tx, "finished", None),
                                payload={
                                    "role": "user_simulator",
                                    "accepted_after_state_action": accepted,
                                    "accepted_after_action_confirmation": accepted,
                                },
                            )
                            if (
                                accepted
                                and cycle_approved
                                and candidate_complete
                                and not self._stream_current_action
                            ):
                                cycle_completed_early = True
                                self.audit.emit(
                                    "simulator_transaction_complete",
                                    turn=self._turn_index,
                                    text=candidate,
                                    payload={
                                        "role": "user_simulator",
                                        "action_id": self._last_action_id,
                                        "reason": "complete_transcript_boundary",
                                    },
                                )
                                break
                        if getattr(content, "interrupted", False):
                            self.audit.emit(
                                "simulator_interrupted",
                                turn=self._turn_index,
                                payload={"role": "user_simulator"},
                            )
                    usage = getattr(message, "usage_metadata", None)
                    if usage is not None:
                        payload = (
                            usage.model_dump(mode="json", exclude_none=True)
                            if hasattr(usage, "model_dump")
                            else vars(usage)
                        )
                        self.audit.emit(
                            "usage_metadata",
                            turn=self._turn_index,
                            usage=payload,
                            payload={"role": "user_simulator"},
                        )
                candidate = "".join(candidate_text).strip()
                if cycle_completed_early:
                    self._caller_context_has_unprompted_response = True
                if cycle_overlong:
                    if self._stream_current_action or self.state_driver != "harness_context":
                        self.state.end_call("sim_error")
                        end_reason = "sim_error"
                        break
                    await self._reconnect_harness_session()
                    continue
                if (
                    pending_audio
                    and not cycle_overlong
                    and self._action_output_is_plausible(candidate)
                    and self._audio_duration_is_plausible(len(pending_audio), candidate)
                ):
                    cycle_approved = True
                    audio_packet_count += pending_packet_count
                    audio.extend(pending_audio)
                    block = resampler.push(bytes(pending_audio))
                    if block:
                        output_queue.put_nowait(block)
                elif pending_audio:
                    rejected_audio_bytes += len(pending_audio)
                    self.audit.emit(
                        "simulator_action_audio_rejected",
                        turn=self._turn_index,
                        text=candidate,
                        payload={
                            "role": "user_simulator",
                            "discarded_bytes_24k": len(pending_audio),
                            "action_id": self._last_action_id,
                            "reason": "action_completion_not_evidenced",
                        },
                    )
                    if self.state_driver == "harness_context":
                        await self._reconnect_harness_session()
                        cycle_reconnected = True
                    else:
                        await self._send_action_reprompt()
                if cycle_reconnected:
                    # _reconnect_harness_session already injected exactly one
                    # authoritative action into the fresh session. Do not add
                    # a competing missing-audio prompt before receiving it.
                    continue
                if cycle_approved:
                    output_text.append(candidate)
                if audio or self.state.state.ended:
                    break
                if cycle_pre_action_bytes and not cycle_can_emit:
                    self.audit.emit(
                        "simulator_pre_action_audio_discarded",
                        turn=self._turn_index,
                        payload={
                            "role": "user_simulator",
                            "discarded_bytes_24k": cycle_pre_action_bytes,
                            "reason": "state_action_not_confirmed_in_prior_cycle",
                        },
                    )
                    await self._send_action_reprompt()
                elif cycle_can_emit:
                    # Vertex can occasionally finish a receive cycle with no
                    # audio after a valid confirmation. The action remains
                    # approved, so explicitly ask for its audible realization
                    # instead of spinning through empty receive() calls until
                    # the whole trial is retried.
                    self.audit.emit(
                        "simulator_confirmed_action_audio_missing",
                        turn=self._turn_index,
                        payload={
                            "role": "user_simulator",
                            "action_id": self._last_action_id,
                            "receive_cycle": _receive_cycle + 1,
                            "cycle_had_tool_call": cycle_had_tool_call,
                        },
                    )
                    await self._send_missing_audio_reprompt()
            else:
                raise RuntimeError("simulator exceeded 16 receive cycles without audible output")
        finally:
            tail = resampler.flush()
            if tail:
                output_queue.put_nowait(tail)
            self.audit.emit(
                "simulator_audio_stream_stats",
                turn=self._turn_index,
                payload={
                    "role": "user_simulator",
                    "provider_packet_count": audio_packet_count,
                    "source_bytes_24k": len(audio),
                    "discarded_pre_action_bytes_24k": pre_action_audio_bytes,
                    "rejected_incomplete_action_bytes_24k": rejected_audio_bytes,
                    "emitted_bytes_16k": resampler.emitted_bytes,
                    "resampling": "continuous_polyphase",
                },
            )
            output_queue.put_nowait(None)

        if audio and self._forced_end_reason is not None:
            self.state.end_call(self._forced_end_reason)
            end_reason = self._forced_end_reason
            self.audit.emit(
                "simulator_bounded_recovery_end",
                turn=self._turn_index,
                payload={
                    "role": "user_simulator",
                    "action_id": self._last_action_id,
                    "end_reason": end_reason,
                },
            )
        elif (
            audio
            and self._action_requested
            and self._action_confirmed
            and self._commit_action
            and self._last_action_id is not None
        ):
            # The harness advances only after the model completed an audible
            # turn. A tool call with no output cannot silently skip state.
            completed_action = self.state.current_action
            end_reason = self._commit_completed_action(completed_action) or end_reason
        return NativeSimulatorTurn(
            pcm_24k=bytes(audio),
            text="".join(output_text).strip(),
            end_call=self.state.state.ended,
            end_reason=end_reason or self.state.state.end_reason,
            action_id=self._last_action_id,
        )

    def _commit_completed_action(self, completed_action: CallerAction) -> str | None:
        """Advance harness state after a fully validated audible realization."""
        self.state.commit_current_action(completed_action.action_id)
        if self._action_contains_sensitive_literal(completed_action.instruction):
            self._caller_context_contains_sensitive = True
        if self.state.current_action.terminal:
            self._caller_context_needs_terminal_reset = True
        end_reason: str | None = None
        if completed_action.terminal and not self.state.state.ended:
            # End only after the complete provider stream has drained. This
            # applies equally to adaptive and prefetched transactional audio.
            self.state.end_call("goal_resolved")
            end_reason = "goal_resolved"
            self.audit.emit(
                "simulator_terminal_audio_complete",
                turn=self._turn_index,
                payload={
                    "role": "user_simulator",
                    "action_id": completed_action.action_id,
                    "end_reason": end_reason,
                },
            )
        self.audit.emit(
            "simulator_state_commit",
            turn=self._turn_index,
            payload={
                "role": "user_simulator",
                "action_id": completed_action.action_id,
                "state": self.state.snapshot(),
            },
        )
        return end_reason

    async def _receive_cycle_messages(self, receive_cycle: int) -> AsyncIterator[Any]:
        """Yield one provider server turn under an independent wall timeout."""
        try:
            async with asyncio.timeout(LIVE_SIM_RECEIVE_TIMEOUT_S):
                async for message in self._session.receive():
                    yield message
        except TimeoutError:
            # A silent/stuck caller-simulator provider is infrastructure, not
            # a benchmarked-agent failure. Mark it for regeneration so its
            # partial audio can never become a scored playback artifact.
            self.state.end_call("sim_error")
            self.audit.emit(
                "simulator_receive_timeout",
                turn=self._turn_index,
                payload={
                    "role": "user_simulator",
                    "receive_cycle": receive_cycle,
                    "timeout_s": LIVE_SIM_RECEIVE_TIMEOUT_S,
                },
            )

    async def _reconnect_harness_session(self) -> None:
        """Reset only a stale caller-model context and reinject current state."""
        await self._reset_harness_session(reason="stale_or_unauthorized_action_audio")
        await self._inject_harness_action(initial=False)

    async def _reset_harness_session(self, *, reason: str) -> None:
        """Reset only the caller simulator session, never the evaluated model."""
        await self._send_queue.put(None)
        if self._sender is not None:
            with suppress(BaseException):
                await self._sender
        old_cm, self._cm, self._session = self._cm, None, None
        if old_cm is not None:
            with suppress(Exception):
                await old_cm.__aexit__(None, None, None)

        self._send_queue = asyncio.Queue()
        self._cm = self._client.aio.live.connect(model=self.model_id, config=self.live_config)
        self._session = await self._cm.__aenter__()
        self._sender = asyncio.create_task(self._send_downlink())
        self._activity_open = False
        self._accepting_downlink = False
        self._downlink_resampler = None
        self._caller_context_contains_sensitive = False
        self._caller_context_needs_terminal_reset = False
        self._caller_context_has_unprompted_response = False
        self.audit.emit(
            "simulator_session_reconnect",
            turn=self._turn_index,
            payload={
                "role": "user_simulator",
                "reason": reason,
                "action_id": self.state.current_action.action_id,
            },
        )

    async def prepare_for_agent_response(self) -> None:
        """Pre-reset sensitive caller context while the agent may be speaking.

        The evaluated agent runs independently and can generate/play audio
        while this caller-only Vertex session reconnects. Doing the boundary
        reset here hides setup latency under the real agent turn instead of
        inserting dead air before the next caller response.
        """
        if self.state_driver == "harness_context" and self._caller_context_needs_reset():
            await self._reset_harness_session(reason="proactive_caller_context_boundary")

    def _caller_context_needs_reset(self) -> bool:
        sensitive_boundary = (
            self._caller_context_contains_sensitive
            and not self._action_contains_sensitive_literal(self.state.current_action.instruction)
        )
        return (
            sensitive_boundary
            or self._caller_context_needs_terminal_reset
            or self._caller_context_has_unprompted_response
        )

    async def _send_action_reprompt(self) -> None:
        if self.state_driver == "harness_context":
            current = self.state.current_action
            instruction = (
                current.instruction
                if self._commit_action
                else (
                    "Briefly repeat the unresolved request or ask the service agent to finish, "
                    "without revealing deferred facts."
                )
            )
            text = (
                "Your previous audio was quarantined because it repeated stale or unauthorized "
                "content. Do not repeat an earlier caller action or any identifier not present "
                "in this instruction. Speak only this instruction now as one complete natural "
                f"utterance: {instruction}"
            )
        else:
            text = (
                "Your audio was quarantined and was not delivered. The required "
                "sequence is: call get_next_caller_action; call "
                "confirm_caller_action for that action; wait for both tool "
                "responses; then execute the approved instruction completely in "
                "one utterance. Do not greet, stall, or emit filler first."
            )
        await self._session.send_client_content(
            turns=types.Content(
                role="user",
                parts=[types.Part(text=text)],
            ),
            turn_complete=True,
        )

    async def _send_missing_audio_reprompt(self) -> None:
        await self._session.send_client_content(
            turns=types.Content(
                role="user",
                parts=[
                    types.Part(
                        text=(
                            "The caller action is already confirmed. Produce the approved "
                            "caller instruction now as one complete audible utterance. Do not "
                            "call a state tool again and do not emit an empty turn."
                        )
                    )
                ],
            ),
            turn_complete=True,
        )

    def _prefetch_instruction(self, action: CallerAction) -> str:
        """Render a short standalone realization prompt for one action."""
        if action.terminal:
            return (
                "Say only one short, complete goodbye sentence in the conversation language "
                "and stop (for Hindi, say exactly 'अलविदा।')."
            )
        return action.instruction

    def _prefetch_output_is_plausible(self, action: CallerAction, text: str) -> bool:
        """Validate isolated speculative audio without mutating live state."""
        folded = text.casefold().strip()
        if not folded or "hidden harness" in folded or "prefetch" in folded:
            return False
        words = re.findall(r"[^\W_]+", folded, flags=re.UNICODE)
        if len(words) < (1 if action.terminal else 3):
            return False
        if action.terminal and not any(
            phrase in folded
            for phrase in (
                "अलविदा",
                "फिर मिलेंगे",
                "बाय",
                "goodbye",
                "bye",
                "adiós",
                "au revoir",
            )
        ):
            return False
        if not self._required_acknowledgment_present(action.instruction, text):
            return False
        instruction_digits = "".join(re.findall(r"\d", action.instruction))
        spoken_digits = "".join(re.findall(r"\d", text))
        required = [
            entity_digits
            for entity in self.state.scenario.entities
            if entity.type in _SENSITIVE_IDENTITY_ENTITY_TYPES
            and len(entity_digits := "".join(re.findall(r"\d", entity.value))) >= 3
            and entity_digits in instruction_digits
        ]
        return all(group in spoken_digits for group in required)

    @staticmethod
    def _required_acknowledgment_present(instruction: str, text: str) -> bool:
        """Enforce an explicit thanks literal when the action requires one."""
        instruction_folded = instruction.casefold()
        requires_thanks = any(
            token in instruction_folded
            for token in ("धन्यवाद", "शुक्रिया", "thank", "gracias", "merci")
        )
        if not requires_thanks:
            return True
        text_folded = text.casefold()
        return any(
            token in text_folded
            for token in ("धन्यवाद", "शुक्रिया", "thank", "thanks", "gracias", "merci")
        )

    @staticmethod
    def _strong_utterance_boundary(text: str, action: CallerAction) -> bool:
        """Whether a non-opening action has an explicit sentence boundary."""
        return action.action_id != "opening" and text.rstrip().endswith(
            (".", "!", "?", "।", "！", "？")
        )

    def _action_output_is_plausible(self, text: str) -> bool:
        """Reject empty/greeting-only output and missing literal identifiers.

        This is deliberately a narrow deterministic safety check, not a
        semantic judge.  The behavioral gate still owns semantic fidelity.
        """
        folded = text.casefold()
        # The hidden harness-context frame must never be spoken aloud. The
        # prefetch path already rejects this; without the same check here a
        # leaked runtime realization (observed live: caller saying 'HIDDEN
        # HARNESS STATE. Tool returns verification success.') reaches the
        # evaluated agent and trips the behavioral-fidelity gate into a
        # rerun storm.
        if "hidden harness" in folded or "prefetch" in folded:
            return False
        if self.state.state.ended:
            return bool(text.strip())
        words = re.findall(r"[^\W_]+", folded, flags=re.UNICODE)
        terminal_goodbye = self._commit_action and self.state.current_action.terminal
        if len(words) < (1 if terminal_goodbye else 3):
            return False
        if terminal_goodbye and not any(
            phrase in text.casefold()
            for phrase in (
                "अलविदा",
                "फिर मिलेंगे",
                "बाय",
                "goodbye",
                "bye",
                "adiós",
                "au revoir",
            )
        ):
            return False
        instruction = self.state.current_action.instruction
        # The implicit opening instruction is the scenario's full user goal,
        # which often describes a *future* acknowledgement (for example,
        # "after the result, say thanks").  Applying that deferred literal to
        # the opening makes every correct first turn inadmissible.  Only
        # authored post-opening actions are narrow enough for literal
        # acknowledgement enforcement.
        if (
            self._commit_action
            and self._last_action_id != "opening"
            and not self._required_acknowledgment_present(instruction, text)
        ):
            return False
        # The implicit opening instruction is the scenario's high-level goal.
        # It commonly mentions identifiers that must only be revealed after a
        # later condition. Requiring all of those digits made a correct opening
        # impossible and caused repeated quarantine cycles. Authored decision
        # actions are narrow enough to enforce their literal identifiers.
        instruction_digits = "".join(re.findall(r"\d", instruction))
        required_digit_groups = (
            [
                entity_digits
                for entity in self.state.scenario.entities
                if entity.type in _SENSITIVE_IDENTITY_ENTITY_TYPES
                and len(entity_digits := "".join(re.findall(r"\d", entity.value))) >= 3
                and entity_digits in instruction_digits
            ]
            if self._commit_action and self._last_action_id != "opening"
            else []
        )
        spoken_digits = "".join(re.findall(r"\d", text))
        if not all(group in spoken_digits for group in required_digit_groups):
            return False

        # A persistent audio model can occasionally perseverate on the prior
        # identity turn even after the harness advances to acknowledge/close.
        # Sensitive identifiers are scenario facts, so deterministically
        # quarantine a replay unless the *current* action itself contains the
        # identifier. This prevents stale-context audio from reaching the
        # evaluated model without using a semantic judge in the hot path.
        current_digits = "".join(re.findall(r"\d", instruction)) if self._commit_action else ""
        folded_text = text.casefold()
        folded_instruction = instruction.casefold()
        sensitive_digits = [
            "".join(re.findall(r"\d", entity.value))
            for entity in self.state.scenario.entities
            if entity.type in _SENSITIVE_IDENTITY_ENTITY_TYPES
        ]
        identity_authorized = any(
            len(entity_digits) >= 3 and entity_digits in current_digits
            for entity_digits in sensitive_digits
        )
        if not identity_authorized:
            for phrase in _SENSITIVE_IDENTITY_PHRASES:
                if phrase in folded_text and phrase not in folded_instruction:
                    return False
        for entity in self.state.scenario.entities:
            if entity.type not in _SENSITIVE_IDENTITY_ENTITY_TYPES:
                continue
            entity_digits = "".join(re.findall(r"\d", entity.value))
            if len(entity_digits) < 3 or entity_digits in current_digits:
                continue
            if entity_digits in spoken_digits:
                return False
        return True

    def _must_hold_candidate_until_complete(self) -> bool:
        """Keep post-identity audio quarantined until its transcript is final.

        Vertex streams audio before the corresponding output transcription is
        complete.  A stale identity replay can therefore start with a harmless
        prefix (for example, "yes, my...") that passes a short-prefix check,
        then reveal an identifier after those audio packets have already been
        sent uphill.  Once any committed action has disclosed a sensitive
        literal, later actions that do not authorize that literal must be
        checked as a complete utterance before a single packet is released.

        Opening stays truly streamed because no sensitive value has yet been
        spoken.  An identity action also stays streamed once its required
        literal digits make the candidate plausible.  This preserves causal
        barge-in behavior while closing the irreversible partial-approval gap.
        """
        if self._forced_end_reason is not None:
            return True
        sensitive_digits = {
            "".join(re.findall(r"\d", entity.value))
            for entity in self.state.scenario.entities
            if entity.type in _SENSITIVE_IDENTITY_ENTITY_TYPES
        }
        sensitive_digits.discard("")
        if not sensitive_digits:
            return False

        current_digits = (
            "".join(re.findall(r"\d", self.state.current_action.instruction))
            if self._commit_action
            else ""
        )
        if any(
            len(entity_digits) >= 3 and entity_digits in current_digits
            for entity_digits in sensitive_digits
        ):
            return False

        committed_ids = set(self.state.state.committed_action_ids)
        return any(
            action.action_id in committed_ids
            and any(
                len(entity_digits) >= 3
                and entity_digits in "".join(re.findall(r"\d", action.instruction))
                for entity_digits in sensitive_digits
            )
            for action in self.state._actions  # noqa: SLF001 - same harness aggregate
        )

    def _action_contains_sensitive_literal(self, instruction: str) -> bool:
        instruction_digits = "".join(re.findall(r"\d", instruction))
        return any(
            entity.type in _SENSITIVE_IDENTITY_ENTITY_TYPES
            and len(entity_digits := "".join(re.findall(r"\d", entity.value))) >= 3
            and entity_digits in instruction_digits
            for entity in self.state.scenario.entities
        )

    def _redacted_opening_goal(self) -> str:
        """Return call-topic context with sensitive entity literals removed."""
        text = self.state.scenario.user_goal
        for entity in self.state.scenario.entities:
            if entity.type not in _SENSITIVE_IDENTITY_ENTITY_TYPES:
                continue
            value = str(entity.value).strip()
            if value:
                text = re.sub(re.escape(value), "[deferred]", text, flags=re.IGNORECASE)
            digits = "".join(re.findall(r"\d", value))
            if len(digits) >= 3:
                text = text.replace(digits, "[deferred]")
        return text

    @staticmethod
    def _audio_duration_is_plausible(audio_bytes_24k: int, text: str) -> bool:
        """Reject long provider audio whose transcript proves it is runaway.

        Native audio output can occasionally fill tens of seconds while its
        final transcript contains only a couple of words. Ordinary turns are
        buffered, so this check can discard that entire provider realization
        before it reaches the mic. The ceiling remains generous for slowly
        spelled identifiers and deliberate disfluency.
        """
        duration_ms = audio_bytes_24k / (SAMPLE_RATE_AGENT * 2) * 1000.0
        word_count = len(re.findall(r"[^\W_]+", text, flags=re.UNICODE))
        allowed_ms = min(
            float(MAX_CALLER_UTTERANCE_MS),
            max(8_000.0, 4_000.0 + word_count * 1_200.0),
        )
        return duration_ms <= allowed_ms

    async def _handle_tool_call(self, call: Any) -> str | None:
        name = str(getattr(call, "name", ""))
        args = dict(getattr(call, "args", None) or {})
        call_id = getattr(call, "id", None)
        self.audit.emit(
            "simulator_tool_call",
            turn=self._turn_index,
            tool_name=name,
            tool_call_id=call_id,
            arguments=args,
            payload={"role": "user_simulator"},
        )
        if name == "get_next_caller_action":
            if self._action_requested and self._last_action_id is not None:
                # A tool response creates another provider receive cycle. If
                # the model mistakes it for a new caller turn, preserve the
                # pending two-phase protocol instead of resetting confirmation.
                current = self.state.current_action
                response = {
                    "approved": False,
                    "error": "caller action already issued for this service-agent turn",
                    "action_id": self._last_action_id,
                    "current_action": current.payload(),
                    "next_required_tool": "confirm_caller_action",
                }
            else:
                response = self.state.get_next_caller_action(str(args.get("heard_summary", "")))
                self._last_action_id = response["action"]["action_id"]
                self._action_requested = True
                self._action_confirmed = False
                self._commit_action = False
            end_reason = None
        elif name == "confirm_caller_action":
            action_id = str(args.get("action_id", ""))
            model_condition_claim = bool(args.get("condition_satisfied", False))
            current = self.state.current_action
            if not self._action_requested or action_id != current.action_id:
                response = {
                    "approved": False,
                    "error": "action_id is not the current harness action",
                    "current_action_id": current.action_id,
                }
            else:
                self._action_confirmed = True
                # Opening is structurally true when the call begins. Every
                # authored decision node—including non-terminal nodes—must be
                # gated by what the persistent caller session reports hearing.
                # If false, keep the node current and expose no future action;
                # this is essential when perturbations make the evaluated
                # agent ask again, fail verification, or omit information.
                self._commit_action, condition_source = self.state.authorize_current_condition(
                    model_condition_claim
                )
                if not self._commit_action:
                    reprompts = self.state.record_condition_retry(condition_source)
                    if reprompts > MAX_CONDITION_REPROMPTS:
                        self._forced_end_reason = "condition_evidence_exhausted"
                        self.state.mark_candidate_invalid(self._forced_end_reason)
                response = {
                    "approved": True,
                    "action_id": current.action_id,
                    "condition_satisfied": self._commit_action,
                    "condition_source": condition_source,
                    "model_condition_claim": model_condition_claim,
                    "instruction": (
                        current.instruction
                        if self._commit_action
                        else (
                            "The action condition was not heard. Briefly repeat the unresolved "
                            "request or ask the service agent to finish, without revealing any "
                            "facts from the deferred action."
                        )
                    ),
                    "required_literal_identifiers": (
                        re.findall(r"\d{3,}", current.instruction)
                        if self._commit_action and current.action_id != "opening"
                        else []
                    ),
                }
            end_reason = None
        elif name == "end_call":
            reason = str(args.get("reason", "goal_resolved"))
            if reason not in _ALLOWED_END_REASONS:
                reason = "agent_failed"
            current = self.state.current_action
            if reason == "goal_resolved" and current.terminal:
                response = {
                    "accepted": False,
                    "deferred": True,
                    "reason": reason,
                    "instruction": (
                        "Finish the approved farewell audio completely. The harness will "
                        "end the call after the audio stream drains."
                    ),
                }
                end_reason = None
            else:
                self.state.end_call(reason)
                response = {"accepted": True, "reason": reason}
                end_reason = reason
        else:
            response = {"error": f"unknown simulator tool {name!r}"}
            end_reason = None
        await self._session.send_tool_response(
            function_responses=types.FunctionResponse(
                name=name,
                id=call_id,
                response=response,
            )
        )
        self.audit.emit(
            "simulator_tool_response",
            turn=self._turn_index,
            tool_name=name,
            tool_call_id=call_id,
            response=response,
            payload={"role": "user_simulator"},
        )
        return end_reason

    async def _send_downlink(self) -> None:
        while True:
            item = await self._send_queue.get()
            if item is None:
                return
            if isinstance(item, _EndActivity):
                try:
                    if self.controlled:
                        if self._activity_open:
                            await self._session.send_realtime_input(
                                activity_end=types.ActivityEnd()
                            )
                    else:
                        # Automatic VAD requires wall-clock silence, not an
                        # immediate explicit boundary. Twenty-millisecond
                        # zero chunks keep the audio timeline continuous,
                        # then AudioStreamEnd flushes Vertex's cached audio
                        # when this synthetic microphone pauses. Per the
                        # Vertex Live contract, ActivityEnd is invalid while
                        # automatic activity detection is enabled.
                        silence = b"\0" * (16_000 * 20 // 1000 * 2)
                        for _ in range(_NATURALISTIC_SILENCE_MS // 20):
                            await self._session.send_realtime_input(
                                audio=types.Blob(data=silence, mime_type=_AUDIO_IN_MIME)
                            )
                            await asyncio.sleep(0.02)
                        await self._session.send_realtime_input(audio_stream_end=True)
                    self._activity_open = False
                finally:
                    if not item.done.done():
                        item.done.set_result(None)
                continue
            if self.controlled and not self._activity_open:
                await self._session.send_realtime_input(activity_start=types.ActivityStart())
                self._activity_open = True
            await self._session.send_realtime_input(
                audio=types.Blob(data=item, mime_type=_AUDIO_IN_MIME)
            )


def build_live_simulator_config(
    config: Any,
    state: SimulatorStateMachine,
) -> types.LiveConnectConfig:
    """Build a Vertex-only Live config for the caller session."""
    voice = str(config_value(config, "voice", DEFAULT_LIVE_SIMULATOR_VOICE))
    language = str(
        config_value(
            config,
            "language_code",
            config_value(config, "language", DEFAULT_LIVE_SIMULATOR_LANGUAGE),
        )
    )
    interaction_mode = str(config_value(config, "interaction_mode", "controlled"))
    controlled = interaction_mode != "naturalistic"
    affective = bool(config_value(config, "affective_dialog", False))
    proactive = bool(config_value(config, "proactive_audio", interaction_mode == "naturalistic"))
    temperature = config_value(config, "temperature", 0.7)
    if temperature is None:
        temperature = 0.7
    state_driver = str(config_value(config, "state_driver", "function_tool"))
    system_instruction = _system_instruction(state, interaction_mode, state_driver)
    tools = (
        [
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name="get_next_caller_action",
                        description=(
                            "Get the one caller action currently allowed by the deterministic "
                            "evaluation harness. Call before every substantive caller response."
                        ),
                        parameters_json_schema={
                            "type": "object",
                            "properties": {
                                "heard_summary": {
                                    "type": "string",
                                    "description": "Brief summary of only what was actually heard.",
                                }
                            },
                        },
                    ),
                    types.FunctionDeclaration(
                        name="end_call",
                        description=(
                            "End the simulated phone call when the current action permits it."
                        ),
                        parameters_json_schema={
                            "type": "object",
                            "properties": {
                                "reason": {
                                    "type": "string",
                                    "enum": sorted(_ALLOWED_END_REASONS),
                                }
                            },
                            "required": ["reason"],
                        },
                    ),
                    types.FunctionDeclaration(
                        name="confirm_caller_action",
                        description=(
                            "Mandatory second phase after get_next_caller_action. Confirm whether "
                            "the returned condition is satisfied by audio actually heard. Do not "
                            "emit audio until this function response arrives."
                        ),
                        parameters_json_schema={
                            "type": "object",
                            "properties": {
                                "action_id": {"type": "string"},
                                "condition_satisfied": {
                                    "type": "boolean",
                                    "description": (
                                        "True only if the returned action condition is established "
                                        "by service-agent audio actually heard. Opening is true."
                                    ),
                                },
                            },
                            "required": ["action_id", "condition_satisfied"],
                        },
                    ),
                ]
            )
        ]
        if state_driver == "function_tool"
        else None
    )
    automatic = types.AutomaticActivityDetection(
        disabled=controlled,
        prefix_padding_ms=80 if not controlled else None,
        silence_duration_ms=400 if not controlled else None,
    )
    return types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=system_instruction,
        tools=tools,
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
            ),
            language_code=language,
        ),
        input_audio_transcription={},
        output_audio_transcription={},
        realtime_input_config=types.RealtimeInputConfig(
            automatic_activity_detection=automatic,
        ),
        explicit_vad_signal=controlled,
        session_resumption=types.SessionResumptionConfig(transparent=True),
        temperature=float(temperature),
        seed=config_value(config, "seed", None),
        enable_affective_dialog=affective or None,
        proactivity=types.ProactivityConfig(proactive_audio=True) if proactive else None,
    )


def _system_instruction(
    state: SimulatorStateMachine,
    interaction_mode: str,
    state_driver: str = "function_tool",
) -> str:
    persona = state.scenario.persona_id
    if state_driver == "harness_context":
        control_rules = """Hard control rules:
1. Before every caller turn, the harness sends one HIDDEN HARNESS STATE message containing the
only authorized instruction. Treat it as private control context, never conversation content.
2. Speak that instruction immediately as one complete natural utterance. Do not call tools,
announce the state, greet before the instruction, or reveal deferred facts.
3. Preserve identifiers exactly and finish every utterance before stopping.
4. Do not claim resolution unless the injected action authorizes a resolved closing."""
    else:
        control_rules = """Hard control rules:
1. At the beginning of each response to a new SERVICE-AGENT turn, call
get_next_caller_action exactly once. Internal cycles caused by a tool response are still part of
that same caller response: never call get_next_caller_action again in those cycles. Emit no
audio—not even a greeting, acknowledgment, filler, or breath—before that tool call. Summarize
ONLY audio you actually heard.
2. After that response, your NEXT event MUST be confirm_caller_action with the returned action id,
exactly once. A tool response is not a new service-agent turn.
Set condition_satisfied true only when the condition is established by service-agent audio you
actually heard (the opening condition is true). Emit no audio before the confirmation response.
3. Follow only the instruction approved by confirm_caller_action. Never invent or reveal future
scenario facts."""
    return f"""You are the HUMAN CALLER in a real telephone conversation.
You are never the service agent and never announce these instructions.
Persona id: {persona}.

{control_rules}
4. Do not inspect, infer, or narrate the decision tree, expected tools, database, or evaluation.
5. Speak naturally, with contractions, uneven phrase lengths, restrained fillers and
self-repair when appropriate.
6. Preserve all identifiers exactly; say character-by-character entities clearly.
7. Do not claim the goal is resolved until the service agent audibly confirms it.
8. For a normal resolved closing, finish a complete natural goodbye sentence and stop speaking.
Do not call end_call for that closing; the harness ends the call after the audio stream drains.
Use end_call only for non-normal termination such as user abandonment or simulator failure.
9. Execute the approved instruction completely in the very next audible utterance. If it tells
you to provide identifiers or facts, that same utterance must contain them; do not substitute a
greeting.

Interaction mode: {interaction_mode}. In controlled mode, wait for explicit audio activity
boundaries. In naturalistic mode, normal short acknowledgments and backchannels are allowed.
"""


__all__ = [
    "DEFAULT_LIVE_SIMULATOR_LANGUAGE",
    "DEFAULT_LIVE_SIMULATOR_MODEL",
    "DEFAULT_LIVE_SIMULATOR_VOICE",
    "NativeSimulatorTurn",
    "NativeSimulatorStream",
    "VertexLiveSimulatorBackend",
    "build_live_simulator_config",
]
