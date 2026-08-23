"""Launch one controlled native-caller trial for every canonical perturbation."""

from __future__ import annotations

import argparse
import json
import time

import httpx
from eval_schemas import Run, SimulatorConfig, SimulatorFeatureFlags

API = "https://gemini-live-eval-api-xiswadvybq-uc.a.run.app"
RELEASE = "v0.11.40-deferred-literal-safe-perturbation-audio-20260823"

# Full ids only: aliases are deliberately excluded so the same PerturbationSpec
# is never qualified twice under two names.
PERTURBATIONS = [
    "noise-cafe-6db",
    "noise-street-4db",
    "noise-traffic-in-4db",
    "noise-crowd-3db",
    "bargein-natural-p20",
    "echo-handset-28db",
    "noise-cafe-10db",
    "telephony-mulaw",
    "combined-cafe10-mulaw",
    "bargein-p1",
    "noise-traffic-in-10db",
    "noise-crowd-10db",
    "bargein-early",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario-id", required=True)
    parser.add_argument("--agent-config-id", required=True)
    parser.add_argument("--clean-baseline-run", required=True)
    args = parser.parse_args()
    suffix = str(int(time.time()))
    run = Run(
        run_id=f"e2e-perturbation-audio-v01140-{suffix}",
        agent_config_ids=[args.agent_config_id],
        scenario_set=[args.scenario_id],
        perturbations=PERTURBATIONS,
        # The already-qualified clean run remains the baseline; this run is a
        # pure perturbation matrix with exactly one execution per condition.
        k_clean=0,
        k_perturbed=1,
        simulator_config=SimulatorConfig(
            backend="gemini_live_native",
            voice="Aoede",
            language_code="hi-IN",
            interaction_mode="controlled",
            vad_mode="explicit",
            state_driver="harness_context",
            temperature=0.2,
            seed=42,
            simulator_release="vertex-live-native-v4-prefetched-transactional",
            feature_flags=SimulatorFeatureFlags(
                live_native_enabled=True,
                transactional_prefetch_enabled=True,
            ),
        ),
        metadata={
            "purpose": "perturbed user-audio integrity qualification",
            "release": RELEASE,
            "clean_baseline_run": args.clean_baseline_run,
            "expected_semantics": {
                "noise_and_telephony": "degraded caller channel without transport truncation",
                "bargein": "only explicitly interrupted agent speech may be cut",
                "echo": "explicit VAD stress condition, never active in clean",
            },
        },
    )
    with httpx.Client(base_url=API, timeout=60.0) as client:
        response = client.post("/runs?launch=true", json=run.model_dump(mode="json"))
        response.raise_for_status()
        print(
            json.dumps(
                {"run_id": run.run_id, "perturbations": PERTURBATIONS, **response.json()},
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
