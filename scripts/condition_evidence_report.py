#!/usr/bin/env python3
"""Emit a hash-bound development condition-evidence report offline.

Wilson intervals are descriptive per-slice uncertainty only.  This command
does not perform significance testing, qualification, threshold selection,
or release promotion, and it never calls a model or network service.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from eval_evidence import (
    CorpusError,
    evaluate_corpus,
    load_corpus,
    summarize_candidate_trials,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus_dir", help="hash-verified corpus bundle directory")
    parser.add_argument(
        "--trial-dir",
        action="append",
        default=[],
        help="candidate trial artifact directory; repeat to retain raw distributions",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="exclusive-create JSON output path (default: stdout)",
    )
    args = parser.parse_args(argv)

    try:
        report = evaluate_corpus(load_corpus(args.corpus_dir))
        if args.trial_dir:
            report["candidate_trials"] = summarize_candidate_trials(args.trial_dir)
        rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        if args.output is None:
            print(rendered, end="")
        else:
            with args.output.open("x", encoding="utf-8") as handle:
                handle.write(rendered)
    except (CorpusError, FileExistsError, OSError) as exc:
        print(f"condition evidence report refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
