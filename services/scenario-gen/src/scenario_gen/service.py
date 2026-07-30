"""Thin CLI entry: ``python -m scenario_gen --input contract.json --out DIR --n 5``.

Wires real google-genai clients from the environment (Vertex, project
``account-pocs`` by default, location ``global`` — text models resolve on the
global endpoint per findings.md) and runs the full §6 pipeline.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from .intake import InputContractError, validate_input_contract
from .models import GenConfig
from .pipeline import GenClients, generate_pool


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scenario_gen",
        description="Live Eval Bench scenario-generation pipeline (spec §6).",
    )
    parser.add_argument("--input", required=True, help="Path to the §4.3 input-contract JSON.")
    parser.add_argument("--out", required=True, help="Output directory for scenarios + report.")
    parser.add_argument("--n", type=int, default=5, help="Single-intent scenarios to generate.")
    parser.add_argument("--multi", type=int, default=1, help="Multi-intent scenarios.")
    parser.add_argument("--adversarial", type=int, default=1, help="Adversarial scenarios.")
    parser.add_argument("--entity-stress", type=float, default=0.5, help="Difficulty dial 0..1.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--brain-model", default=None, help="Override generation model.")
    parser.add_argument("--review-model", default=None, help="Override Pro-tier model.")
    parser.add_argument(
        "--stress-model",
        action="append",
        default=None,
        help="Stress-test model (repeatable); default gemini-3.1-pro-preview.",
    )
    return parser


def _make_client():
    from google import genai

    project = os.environ.get("GOOGLE_CLOUD_PROJECT", "account-pocs")
    return genai.Client(vertexai=True, project=project, location="global")


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
    try:
        use_case = validate_input_contract(raw)
    except InputContractError as exc:
        print("Input contract invalid:", file=sys.stderr)
        for err in exc.errors:
            print(f"  - {err}", file=sys.stderr)
        return 2

    config = GenConfig(
        n_single=args.n,
        n_multi=args.multi,
        n_adversarial=args.adversarial,
        entity_stress=args.entity_stress,
        seed=args.seed,
        brain_model=args.brain_model,
        review_model=args.review_model,
        stress_models=args.stress_model or ["gemini-3.1-pro-preview"],
        output_dir=args.out,
    )
    client = _make_client()
    clients = GenClients(brain=client, review=client)
    report = asyncio.run(generate_pool(clients, use_case, config))

    print(f"Pool: {len(report.scenario_ids)} scenario(s) -> {args.out}")
    print(
        f"Counts: generated={report.counts.generated} "
        f"passed_consistency={report.counts.passed_consistency} "
        f"discarded={report.counts.discarded} stress_passed={report.counts.stress_passed}"
    )
    for discard in report.discards:
        print(f"  discarded {discard.scenario_id}: {discard.reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
