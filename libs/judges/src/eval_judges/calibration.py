"""Judge calibration harness (spec §9.8, tasks 6.6/6.7).

Discipline: every judge ships only after quadratic-weighted Cohen's κ vs
adjudicated human labels lands in the human IAA band (EVA-Bench: 0.777-0.845),
with a Spearman-ρ-vs-κ divergence check (≤ ~0.01) to rule out systematic
calibration bias, plus a stochasticity probe (re-judge 3×) so judge noise is
quantified before trusting small score deltas.

Math is hand-rolled pure Python (no scipy in this library) and unit-tested
against hand-computed values.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "CalibrationItem",
    "CalibrationReport",
    "CalibrationSet",
    "StochasticityReport",
    "agreement_matrix",
    "quadratic_weighted_kappa",
    "run_calibration",
    "spearman_rho",
    "stochasticity_probe",
]


# ------------------------------------------------------------------ dataset


@dataclass
class CalibrationItem:
    """One labeled calibration conversation/utterance."""

    id: str
    inputs: dict[str, Any]
    human_label: float
    planted: bool = False
    corruption: str | None = None


@dataclass
class CalibrationSet:
    """A labeled set (§9.8.1): human-annotated + seeded corrupted samples."""

    items: list[CalibrationItem]

    @classmethod
    def load_jsonl(cls, path: str | Path) -> CalibrationSet:
        """Load ``{id, inputs, human_label, planted, corruption}`` per line."""
        items: list[CalibrationItem] = []
        for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
            items.append(
                CalibrationItem(
                    id=str(record["id"]),
                    inputs=dict(record["inputs"]),
                    human_label=float(record["human_label"]),
                    planted=bool(record.get("planted", False)),
                    corruption=record.get("corruption"),
                )
            )
        return cls(items=items)

    def __len__(self) -> int:
        return len(self.items)


# ------------------------------------------------------------------- math


def quadratic_weighted_kappa(
    human: list[float], judge: list[float], labels: list[float] | None = None
) -> float:
    """Quadratic-weighted Cohen's κ for ordinal (1-3) or binary labels.

    κ_w = 1 - Σ w_ij O_ij / Σ w_ij E_ij, with w_ij = (i-j)² / (K-1)²,
    O the observed confusion matrix and E the outer product of marginals
    (scaled to the same total). Perfect agreement → 1; chance → 0.
    """
    if len(human) != len(judge) or not human:
        raise ValueError("human and judge label lists must be equal-length and non-empty")
    cats = sorted(set(labels) if labels is not None else set(human) | set(judge))
    if len(cats) < 2:
        # Degenerate: a single category observed everywhere ⇒ no disagreement
        # is expressible; report perfect agreement iff the lists match.
        return 1.0 if human == judge else 0.0
    index = {c: i for i, c in enumerate(cats)}
    k = len(cats)
    n = len(human)

    observed = [[0.0] * k for _ in range(k)]
    for h, j in zip(human, judge, strict=True):
        observed[index[h]][index[j]] += 1.0

    row = [sum(observed[i]) for i in range(k)]
    col = [sum(observed[i][j] for i in range(k)) for j in range(k)]

    num = 0.0
    den = 0.0
    denom_scale = (k - 1) ** 2
    for i in range(k):
        for j in range(k):
            w = (i - j) ** 2 / denom_scale
            expected = row[i] * col[j] / n
            num += w * observed[i][j]
            den += w * expected
    if den == 0.0:
        return 1.0 if num == 0.0 else 0.0
    return 1.0 - num / den


def _ranks(values: list[float]) -> list[float]:
    """Average ranks (ties share the mean rank), 1-based."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        mean_rank = (i + j) / 2 + 1
        for idx in order[i : j + 1]:
            ranks[idx] = mean_rank
        i = j + 1
    return ranks


def spearman_rho(a: list[float], b: list[float]) -> float:
    """Spearman rank correlation: Pearson on average ranks (tie-safe).

    Returns ``nan`` when either side has zero rank variance (constant list).
    """
    if len(a) != len(b) or not a:
        raise ValueError("lists must be equal-length and non-empty")
    ra, rb = _ranks(a), _ranks(b)
    n = len(a)
    mean_a = sum(ra) / n
    mean_b = sum(rb) / n
    cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(ra, rb, strict=True))
    var_a = sum((x - mean_a) ** 2 for x in ra)
    var_b = sum((y - mean_b) ** 2 for y in rb)
    if var_a == 0.0 or var_b == 0.0:
        return math.nan
    return cov / math.sqrt(var_a * var_b)


def agreement_matrix(
    human: list[float], judge: list[float], labels: list[float] | None = None
) -> tuple[list[float], list[list[int]]]:
    """Confusion matrix (rows = human, cols = judge) over sorted labels."""
    cats = sorted(set(labels) if labels is not None else set(human) | set(judge))
    index = {c: i for i, c in enumerate(cats)}
    matrix = [[0] * len(cats) for _ in cats]
    for h, j in zip(human, judge, strict=True):
        matrix[index[h]][index[j]] += 1
    return cats, matrix


# ---------------------------------------------------------------- harness


@dataclass
class CalibrationReport:
    """Per-judge calibration outcome (§9.8.2) — persisted with the judge pin."""

    judge_name: str
    model_id: str
    prompt_hash: str
    n: int
    item_results: list[dict[str, Any]]  # {id, human, judge, planted, corruption}
    kappa: float
    rho: float
    rho_kappa_divergence: float
    labels: list[float]
    matrix: list[list[int]]
    bias_ok: bool
    kappa_target_band: tuple[float, float] = (0.777, 0.845)

    def to_markdown(self) -> str:
        lines = [
            f"# Calibration report — {self.judge_name}",
            "",
            f"- model: `{self.model_id}`",
            f"- prompt hash: `{self.prompt_hash}`",
            f"- items: {self.n}",
            f"- quadratic-weighted kappa: **{self.kappa:.4f}** "
            f"(human IAA band {self.kappa_target_band[0]}-{self.kappa_target_band[1]})",
            f"- spearman rho: {self.rho:.4f}"
            if not math.isnan(self.rho)
            else "- spearman rho: n/a (zero variance)",
            f"- |rho - kappa| divergence: {self.rho_kappa_divergence:.4f} "
            f"({'OK' if self.bias_ok else 'BIAS SUSPECTED — investigate'}; bar ~0.01)",
            "",
            "## Agreement matrix (rows = human, cols = judge)",
            "",
        ]
        header = "| human \\ judge | " + " | ".join(str(c) for c in self.labels) + " |"
        lines.append(header)
        lines.append("|" + "---|" * (len(self.labels) + 1))
        for label, row in zip(self.labels, self.matrix, strict=True):
            lines.append(f"| {label} | " + " | ".join(str(v) for v in row) + " |")
        lines += ["", "## Disagreements", ""]
        disagreements = [r for r in self.item_results if r["human"] != r["judge"]]
        if not disagreements:
            lines.append("(none)")
        for r in disagreements:
            planted = f" planted={r['corruption']}" if r.get("planted") else ""
            lines.append(f"- `{r['id']}`: human={r['human']} judge={r['judge']}{planted}")
        return "\n".join(lines) + "\n"


def _extract_score(output: Any, score_key: str) -> float:
    """Pull the ordinal/binary verdict out of whatever the judge returned."""
    if isinstance(output, dict):
        return float(output[score_key])
    parsed = getattr(output, "parsed", None)
    if isinstance(parsed, dict) and score_key in parsed:
        return float(parsed[score_key])
    value = getattr(output, score_key, None)
    if value is None:
        raise KeyError(f"cannot extract {score_key!r} from judge output {type(output).__name__}")
    return float(value)


async def run_calibration(
    judge: Any,
    calset: CalibrationSet,
    *,
    score_key: str = "rating",
    labels: list[float] | None = None,
    bias_bar: float = 0.01,
) -> CalibrationReport:
    """Judge every item; compare against human labels (§9.8.2).

    ``judge``: anything with ``async judge(**inputs)`` — the core
    :class:`~eval_judges.core.Judge` or a typed wrapper; the verdict is read
    from ``parsed[score_key]`` / attribute ``score_key``.
    """
    item_results: list[dict[str, Any]] = []
    human: list[float] = []
    scores: list[float] = []
    for item in calset.items:
        output = await judge.judge(**item.inputs)
        score = _extract_score(output, score_key)
        human.append(item.human_label)
        scores.append(score)
        item_results.append(
            {
                "id": item.id,
                "human": item.human_label,
                "judge": score,
                "planted": item.planted,
                "corruption": item.corruption,
            }
        )

    kappa = quadratic_weighted_kappa(human, scores, labels=labels)
    rho = spearman_rho(human, scores)
    divergence = abs(rho - kappa) if not math.isnan(rho) else math.nan
    cats, matrix = agreement_matrix(human, scores, labels=labels)

    spec = getattr(judge, "spec", None)
    return CalibrationReport(
        judge_name=getattr(spec, "name", type(judge).__name__),
        model_id=getattr(spec, "model_id", "unknown"),
        prompt_hash=getattr(spec, "prompt_hash", "unknown"),
        n=len(calset),
        item_results=item_results,
        kappa=kappa,
        rho=rho,
        rho_kappa_divergence=divergence,
        labels=cats,
        matrix=matrix,
        bias_ok=(not math.isnan(divergence)) and divergence <= bias_bar,
    )


# ------------------------------------------------- stochasticity probe (6.7)


@dataclass
class StochasticityReport:
    """§9.8.6: judge noise vs trial noise — re-judge the same items n times."""

    n_repeats: int
    per_item: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def mean_variance(self) -> float:
        if not self.per_item:
            return 0.0
        return sum(r["variance"] for r in self.per_item.values()) / len(self.per_item)

    def to_markdown(self) -> str:
        lines = [
            "# Judge stochasticity probe",
            "",
            f"- repeats per item: {self.n_repeats}",
            f"- mean per-item score variance: {self.mean_variance:.6f}",
            "",
            "| item | scores | mean | variance |",
            "|---|---|---|---|",
        ]
        for item_id, r in self.per_item.items():
            scores = ", ".join(f"{s:g}" for s in r["scores"])
            lines.append(f"| `{item_id}` | {scores} | {r['mean']:.3f} | {r['variance']:.6f} |")
        return "\n".join(lines) + "\n"


async def stochasticity_probe(
    judge: Any,
    items: list[CalibrationItem],
    n: int = 3,
    *,
    score_key: str = "rating",
) -> StochasticityReport:
    """Re-judge each item ``n`` times; report per-item population variance."""
    report = StochasticityReport(n_repeats=n)
    for item in items:
        scores: list[float] = []
        for _ in range(n):
            output = await judge.judge(**item.inputs)
            scores.append(_extract_score(output, score_key))
        mean = sum(scores) / n
        variance = sum((s - mean) ** 2 for s in scores) / n
        report.per_item[item.id] = {"scores": scores, "mean": mean, "variance": variance}
    return report
