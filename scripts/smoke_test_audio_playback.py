#!/usr/bin/env python3
"""End-to-End Audio Synthesis, AudioBus Processing, Forensics & Playback Verification Smoke Test."""

from __future__ import annotations

import os
import sys
import numpy as np
from pathlib import Path

from audiobus import (
    ChannelRecorder,
    PlayoutQueue,
    TrialRecorder,
    VirtualClock,
    apply_raised_cosine_decay,
    apply_telephony_filter,
)
from audiobus.perturb import (
    ALawStage,
    AmrWbStage,
    GilbertElliottDropStage,
    JitterStage,
    MicChannelStage,
    NoiseStage,
    RoomStage,
    build_chain,
)
from eval_schemas import (
    AgentConfig,
    BusEvent,
    DegradationSpec,
    NoiseSpec,
    Persona,
    PerturbationSpec,
    Scenario,
)
from eval_metrics.perceptual import (
    evaluate_perceptual_realism,
    prosodic_entrainment_index,
    vocoder_artifact_index,
)
from trial_worker.simulator.disfluency import humanize
from trial_worker.simulator.policy import BackchannelPolicy, sample_fto, cognitive_think_pause
from trial_worker.simulator.state import AffectiveState, SimulatorStateMachine


def test_e2e_audio_pipeline(output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    clock = VirtualClock()
    recorder = TrialRecorder(output_dir, clock, stereo_master=False, comfort_noise_dbfs=-55.0)

    print("--- 1. Testing Simulator Disfluency & Emotion ---")
    import random
    state = AffectiveState(frustration=0.7, confusion=0.4)
    raw_text = "I need to check flight UA482 for tomorrow morning."
    humanized_text = humanize(raw_text, random.Random(42), intensity=1.0, acoustic_cues=True, affective_state=state)
    print(f"Original text:  {raw_text}")
    print(f"Humanized text: {humanized_text}")
    assert len(humanized_text) > 0

    print("\n--- 2. Testing Turn-Taking Chronometry (Ex-Gaussian FTO) ---")
    sampled_gaps = [sample_fto(random.Random(i)) for i in range(10)]
    print(f"Sampled Ex-Gaussian FTOs (ms): {[round(g, 1) for g in sampled_gaps]}")
    assert all(g > 0 for g in sampled_gaps)
    think_pause = cognitive_think_pause("Checking code XK7Q2P...")
    print(f"Cognitive Think Pause on entity: {think_pause:.1f} ms")
    assert think_pause >= 2000.0

    print("\n--- 3. Testing AudioBus Playout with Raised-Cosine Decay Flush ---")
    sink_events = []
    class SimpleSink:
        def emit(self, event_type, ts, **kwargs):
            sink_events.append((event_type, ts, kwargs))

    queue = PlayoutQueue(clock, SimpleSink(), sample_rate=24000)
    # Feed 1 second of 440Hz tone
    t = np.linspace(0, 1.0, 24000)
    sine_pcm = (np.sin(2 * np.pi * 440 * t) * 12000).astype(np.int16).tobytes()
    queue.feed(sine_pcm)
    # Simulate barge-in interruption flush
    flush_res = queue.flush(cause="barge_in", decay_ms=200.0)
    print(f"Barge-in flush result: {flush_res}")
    assert queue.last_decay_pcm is not None
    assert len(queue.last_decay_pcm) > 0

    print("\n--- 4. Testing Audio Recording & Comfort Noise Generator ---")
    recorder.rebase_start_time()
    t_user = np.linspace(0, 2.0, 16000 * 2)
    user_audio = (np.sin(2 * np.pi * 220 * t_user) * 6000).astype(np.int16).tobytes()
    recorder.record_user(user_audio)
    recorder.record_user_dry(user_audio)
    recorder.user.write_silence(500.0)
    
    t_agent = np.linspace(0, 3.0, 24000 * 3)
    agent_audio = (np.sin(2 * np.pi * 160 * t_agent) * 7000).astype(np.int16).tobytes()
    recorder.record_agent(agent_audio)
    recorder.agent.write_silence(600.0)

    recorder.close()
    print(f"Generated artifacts in {output_dir}:")
    for wav_f in output_dir.glob("*.wav"):
        size_kb = wav_f.stat().st_size / 1024
        print(f"  - {wav_f.name}: {size_kb:.1f} KB")

    print("\n--- 5. Running Audio Forensics Audit on Master Playback ---")
    sys.path.insert(0, str(Path(__file__).parent))
    from audio_forensics_audit import audit_trial_directory
    forensics = audit_trial_directory(output_dir)
    print(f"Master WAV Forensics Report:")
    for k, v in forensics.items():
        if k != "forensics":
            print(f"  {k}: {v}")
    assert forensics.get("status") == "PASS"

    print("\n--- 6. Computing EVA-P Perceptual Realism Scores ---")
    user_f0 = [180.0, 190.0, 200.0, 210.0]
    agent_f0 = [140.0, 150.0, 160.0, 170.0]
    ftos = [180.0, 210.0, 240.0, 210.0]
    perceptual_report = evaluate_perceptual_realism(
        agent_pitches=agent_f0,
        user_pitches=user_f0,
        fto_values_ms=ftos,
        sample_rate=16000,
    )
    print("EVA-P Scorecard:")
    for metric, score in perceptual_report.items():
        print(f"  - {metric.upper()}: {score:.3f}")
    assert perceptual_report["eva_p"] >= 0.75

    print("\n[SUCCESS] E2E Audio Pipeline & Playback Verification PASSED!")
    return {
        "forensics": forensics,
        "perceptual": perceptual_report,
    }


if __name__ == "__main__":
    out = Path("artifacts/smoke_audio_test")
    test_e2e_audio_pipeline(out)
