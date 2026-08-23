"""Prepare or explicitly launch the historical k=1 perturbation diagnostic.

The default behavior is a payload-only dry run. Network mutation requires an
explicit API origin, matching immutable release provenance, and ``--yes``.
Stage 2's paired-seed k>=3 matrix supersedes this non-variance-grade tool.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import httpx
from eval_schemas import Run, SimulatorConfig, SimulatorFeatureFlags

try:
    from scripts.qualification_safety import (
        QualificationSafetyError,
        load_verified_release,
        qualification_metadata,
        validate_api_base,
    )
except ModuleNotFoundError:  # Direct ``python scripts/...`` execution.
    from qualification_safety import (  # type: ignore[no-redef]
        QualificationSafetyError,
        load_verified_release,
        qualification_metadata,
        validate_api_base,
    )

# Full ids only: aliases are deliberately excluded so the same PerturbationSpec
# is never diagnosed twice under two names.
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


def build_run(
    *,
    scenario_id: str,
    agent_config_id: str,
    clean_baseline_run: str,
    provenance: dict[str, Any],
    suffix: str,
) -> Run:
    """Build the historical diagnostic payload without performing I/O."""
    return Run(
        run_id=f"e2e-perturbation-audio-diagnostic-{suffix}",
        agent_config_ids=[agent_config_id],
        scenario_set=[scenario_id],
        perturbations=PERTURBATIONS,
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
            "purpose": "perturbed user-audio integrity diagnostic",
            "clean_baseline_run": clean_baseline_run,
            "expected_semantics": {
                "noise_and_telephony": "degraded caller channel without transport truncation",
                "bargein": "only explicitly interrupted agent speech may be cut",
                "echo": "explicit VAD stress condition, never active in clean",
            },
            **qualification_metadata(provenance),
        },
    )


def execute_run(api_base: str, run: Run) -> dict[str, Any]:
    """Launch after explicit operator confirmation."""
    with httpx.Client(base_url=api_base, timeout=60.0) as client:
        response = client.post("/runs?launch=true", json=run.model_dump(mode="json"))
        response.raise_for_status()
        return response.json()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-base", required=True)
    parser.add_argument("--release-record", type=Path, required=True)
    parser.add_argument("--scenario-id", required=True)
    parser.add_argument("--agent-config-id", required=True)
    parser.add_argument("--clean-baseline-run", required=True)
    parser.add_argument("--suffix", help="stable identifier; defaults to the current epoch second")
    parser.add_argument(
        "--yes",
        action="store_true",
        help="launch the printed run payload; omitted means dry run",
    )
    args = parser.parse_args()
    try:
        api_base = validate_api_base(args.api_base)
        _, provenance = load_verified_release(args.release_record)
    except QualificationSafetyError as exc:
        raise SystemExit(f"QUALIFICATION REFUSED: {exc}") from exc

    run = build_run(
        scenario_id=args.scenario_id,
        agent_config_id=args.agent_config_id,
        clean_baseline_run=args.clean_baseline_run,
        provenance=provenance,
        suffix=args.suffix or str(int(time.time())),
    )
    output: dict[str, Any] = {
        "dry_run": not args.yes,
        "api_base": api_base,
        "run_id": run.run_id,
        "request": {
            "method": "POST",
            "path": "/runs?launch=true",
            "json": run.model_dump(mode="json"),
        },
    }
    if args.yes:
        output["launch"] = execute_run(api_base, run)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
