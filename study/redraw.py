"""Conditional redraws of the fixed threshold tasks and their predictive distribution."""

import math
import sys
from pathlib import Path

import numpy as np

from frontier import DESIGN, RAW, ROOT, decide, emit, load, records, require, sha

PLAN = ROOT / "redraw-design.json"
require(
    sha(PLAN) == "c7eaec10a4617a500062cd0953ce9f6fdb09138bee9023810814509bb145f035",
    "Redraw protocol changed",
)
SPEC = load(PLAN)
METHODS = ("complete", "resolve")


def tasks() -> list[dict]:
    source = RAW / "worlds.jsonl"
    require(sha(source) == SPEC["worlds_sha256"], "Redraw input changed")
    rows = [
        r for r in records(source) if r["source"] == "threshold" and r["condition"] == "overlap"
    ]
    require(
        [r["index"] for r in rows] == list(range(DESIGN["families"])), "Incomplete redraw panel"
    )
    return rows


def change_law(row: dict) -> np.ndarray:
    """Rows: coverage gain and completion loss; columns: changes -1, 0 and 1."""
    problem = row["problem"]
    probs = problem["probs"]
    masks = [row["variants"][method]["q"] for method in METHODS]
    law = np.zeros((2, 3))
    for world in range(1 << len(probs)):
        weight = math.prod(p if world >> i & 1 else 1 - p for i, p in enumerate(probs))
        a, b = (decide(problem["plans"], q, q & world) for q in masks)
        law[0, 1 + (b != "D") - (a != "D")] += weight
        law[1, 1 + (a == "P") - (b == "P")] += weight
    return law


def main(folder: Path) -> None:
    rows = tasks()
    thresholds = np.array([r["problem"]["plans"][0].bit_count() for r in rows])
    cutoffs = np.array(
        [
            [round(p * 20) for p in r["problem"]["probs"]] + [0] * (6 - len(r["problem"]["probs"]))
            for r in rows
        ]
    )
    masks = np.array([[r["variants"][method]["q"] for r in rows] for method in METHODS])
    rng = np.random.Generator(np.random.PCG64(SPEC["seed"]))
    batch = SPEC["batch"]
    require(SPEC["replicates"] % batch == 0, "Incomplete final batch")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "redraw.jsonl").open("x") as out:
        for offset in range(0, SPEC["replicates"], batch):
            draws = rng.integers(0, 20, size=(batch, len(rows), 6), dtype=np.int16)
            worlds = np.sum((draws < cutoffs) << np.arange(6), axis=2)
            hits = np.bitwise_count(worlds[:, None, :] & masks)
            # Each panel omits one bit. Exactly k-1 observed passes force deferral.
            completed = (hits >= thresholds).sum(axis=2)
            refused = (hits < thresholds - 1).sum(axis=2)
            for j in range(batch):
                emit(
                    out,
                    {
                        "index": offset + j,
                        "completed": completed[j].tolist(),
                        "refused": refused[j].tolist(),
                    },
                )


def summary(laws: np.ndarray, observed: int, draws: np.ndarray, lower: bool) -> list:
    pmf = np.array([1.0])
    for law in laws:
        pmf = np.convolve(pmf, law)
    require(abs(pmf.sum() - 1) < 1e-10, "Predictive mass mismatch")
    values = np.arange(-len(laws), len(laws) + 1)
    lo, hi = np.searchsorted(pmf.cumsum(), [0.025, 0.975]) - len(laws)
    qlo, qhi = np.quantile(draws, [0.025, 0.975], method="inverted_cdf")
    tail = np.less_equal if lower else np.greater_equal
    return [
        observed,
        f"{values @ pmf:.3f}",
        int(lo),
        int(hi),
        f"{pmf[tail(values, observed)].sum():.8f}",
        f"{draws.mean():.3f}",
        int(qlo),
        int(qhi),
        int(tail(draws, observed).sum()),
    ]


def report(output) -> None:
    rows = tasks()
    laws = np.array([change_law(r) for r in rows])
    sample = list(records(RAW / "redraw.jsonl"))
    require([r["index"] for r in sample] == list(range(SPEC["replicates"])), "Missing redraw")
    completed = np.array([s["completed"] for s in sample])
    refused = np.array([s["refused"] for s in sample])
    settled = completed + refused
    require(
        (completed >= 0).all() and (refused >= 0).all() and (settled <= len(rows)).all(),
        "Invalid redraw totals",
    )
    data = []
    fields = ("Observed", "Mean", "Low", "High", "Tail", "MCMean", "MCLow", "MCHigh", "Hits")
    for i, (name, observed, values) in enumerate(
        (
            ("Coverage", output.numbers["ThresholdExtraResolved"], settled[:, 1] - settled[:, 0]),
            ("Loss", output.numbers["ThresholdFewerCompleted"], completed[:, 0] - completed[:, 1]),
        )
    ):
        result = summary(laws[:, i], observed, values, i == 0)
        output.numbers.update({"Redraw" + name + k: v for k, v in zip(fields, result, strict=True)})
        data.append([name, *result])
    output.numbers.update(RedrawN=len(sample), RedrawSeed=str(SPEC["seed"]))
    output.table("redraw", " & ".join(("Endpoint", *fields)), "lrrrrrrrrr", data)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
