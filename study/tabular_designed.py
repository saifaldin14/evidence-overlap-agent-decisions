"""Exploratory: tabular agents on the five designed interfaces used for language-model training."""

import sys
from pathlib import Path

from environments import ENVIRONMENTS, build
from frontier import RAW, emit
from tabular_rl import learn

SEEDS = range(1, 11)


def main(folder=RAW / "adaptive"):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "tabular-designed.jsonl").open("x") as out:
        for name in ENVIRONMENTS:
            env = build(name)
            top, low = env.predicted()
            row = {
                "environment": name,
                "best_completion": str(top),
                "resolution_optimum_completion": str(low),
            }
            for kind in ("completion", "resolution"):
                row[kind] = [[str(x) for x in learn(env, kind, seed)] for seed in SEEDS]
            emit(out, row)
            print(name, row["completion"][0], row["resolution"][0], flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else RAW / "adaptive")
