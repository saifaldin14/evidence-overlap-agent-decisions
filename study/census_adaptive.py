"""Classify unit-cost and priced query menus; verify constructions exactly and search aligned menus."""

import random
import sys
from fractions import Fraction
from pathlib import Path

from adaptive import Menu, classify, gadget, reduce, separated, solve
from environments import SPEC
from frontier import RAW, emit

FACTS, N = 4, 5
GRID = [0.02, 0.1, 0.3, 0.5, 0.7, 0.9, 0.98]
WEIGHTS = (Fraction(1, 4), Fraction(1), Fraction(4))


def antichains(n):
    def grow(start, menu):
        if menu:
            yield menu
        for x in range(start, 1 << n):
            if not any(x & y in (x, y) for y in menu):
                yield from grow(x + 1, menu + (x,))

    yield from grow(1, ())


def verify(menu, rng):
    info = classify(menu)
    row = {
        "status": info["status"],
        "reason": info["reason"],
        "fixed_plans_separated": separated(reduce(menu)),
    }
    if info["status"] == "conflict":
        row["full_strength"] = bool(info.get("full"))
        losses = {}
        for lam in WEIGHTS:
            task, probs = gadget(menu, lam)
            _, top, low, _ = solve(reduce(menu), task, probs, lam)
            losses[str(lam)] = str(top - low)
        row["construction_loss"] = losses
    else:
        worst = 0.0
        for _ in range(60):
            task = [rng.randint(0, 1) for _ in range(1 << N)]
            if len(set(task)) < 2:
                continue
            probs = [rng.choice(GRID) for _ in range(N)]
            for lam in WEIGHTS:
                _, top, low, _ = solve(menu, task, probs, float(lam))
                worst = max(worst, top - low)
        row["search_max_loss"] = worst
    return row


def main(folder=RAW / "adaptive"):
    folder.mkdir(parents=True, exist_ok=True)
    rng = random.Random(2027)
    with (folder / "census.jsonl").open("x") as out:
        for menu_masks in antichains(FACTS):
            for budget in (1, 2, 3):
                menu = Menu(tuple((m, 1) for m in menu_masks), budget, N)
                emit(
                    out, {"family": "unit", "queries": menu.queries, "budget": budget} | verify(menu, rng)
                )
        seen = set()
        for _ in range(4000):
            queries = tuple(
                sorted(
                    {
                        (rng.randint(1, (1 << FACTS) - 1), rng.randint(1, 3))
                        for _ in range(rng.randint(2, 5))
                    }
                )
            )
            budget = rng.randint(1, 6)
            reduced = reduce(Menu(queries, budget, N))
            if (reduced.queries, budget) in seen:
                continue
            seen.add((reduced.queries, budget))
            emit(
                out,
                {"family": "priced", "queries": reduced.queries, "budget": budget} | verify(reduced, rng),
            )
            out.flush()


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else RAW / "adaptive")
