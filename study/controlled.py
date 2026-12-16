"""Paired generated worlds and exact policy frontiers. No inputs from the pilot."""

from itertools import combinations
from dataclasses import asdict
from random import Random
from math import prod

from frontier import (
    DESIGN,
    RAW,
    Problem,
    code,
    decide,
    emit,
    policy,
    scores,
    require,
    simulate,
    hindsight,
    optimum,
    sequence,
)


def family(kind, index):
    seed = code("controlled", kind, index)
    rng = Random(seed)
    n = rng.randint(3, 6) if kind == "threshold" else 6
    bits = [1 << i for i in range(n)]
    probs = tuple(rng.randint(1, 19) / 20 for _ in bits)
    if kind == "threshold":
        plans = tuple(sum(g) for g in combinations(bits, rng.randint(2, n - 1)))
    else:
        size = rng.randint(2, 5)
        options = [sum(g) for k in (2, 3) for g in combinations(bits, k)]
        rng.shuffle(options)
        plans = []
        for q in options:
            if all(q & a not in (q, a) for a in plans):
                plans.append(q)
            if len(plans) == size:
                break
        plans = tuple(plans)
    rng.shuffle(bits)
    full = (1 << n) - 1
    half = sum(bits[: n // 2])
    menus = {"separate": (half, full ^ half), "overlap": (full ^ bits[0], full ^ bits[1])}
    true = sum(1 << j for j, p in enumerate(probs) if rng.random() < p)
    positive = rng.choice(plans)
    pivot = rng.choice([b for b in bits if positive & b])
    return seed, probs, plans, menus, (true, positive, positive ^ pivot)


def test_policy(p, seed, worlds):
    table = {q: scores(p, 0, 0, q) for q, _ in p.queries}
    variants = {}
    for m in ("complete", "resolve", "entropy", "fixed", "random", "uniform"):
        subject = p if m != "uniform" else Problem((0.5,) * len(p.probs), p.plans, p.queries)
        q = policy(subject, "complete" if m == "uniform" else m, seed)
        decisions = []
        for w in worlds:
            decision = decide(p.plans, q, w & q)
            choice = next((a for a in p.plans if q & w & a == a), None)
            if choice is not None:
                require(choice & w == choice, "Invalid state transition")
            decisions.append((decision, choice))
        variants[m] = {"q": q, "trials": decisions}
    weights = {}
    for lam in DESIGN["weights"]:
        a = policy(p, "resolve", seed, weight=lam)
        gap = max(v[0] for v in table.values()) - table[a][0]
        require(-1e-10 <= gap <= lam / (1 + lam) + 1e-10, "Upper bound violated")
        weights[str(lam)] = [a, gap]
    return {"scores": table, "variants": variants, "weights": weights}


def curve(p, seed, world):
    menu = tuple((q, 2) for q, _ in p.queries) + tuple((1 << k, 1) for k in range(len(p.probs)))
    priced = Problem(p.probs, p.plans, menu)
    for b in range(5):
        fixed = sequence(priced, b)
        best = optimum(priced, b)
        upper = hindsight(priced, b)
        require(fixed <= best + 1e-10 and best <= upper + 1e-10, "Adaptive frontier inconsistency")
        yield dict(
            budget=b,
            fixed=fixed,
            adaptive=best,
            hindsight=upper,
            greedy=simulate(priced, world, "complete", b, seed),
        )


def main(folder=RAW):
    folder.mkdir(exist_ok=True)
    with (folder / "worlds.jsonl").open("x") as output:
        for kind in DESIGN["controlled"]:
            for i in range(DESIGN["families"]):
                seed, probs, plans, menus, worlds = family(kind, i)
                for condition, bundles in menus.items():
                    p = Problem(probs, plans, tuple((m, 1) for m in bundles))
                    row = test_policy(p, seed, worlds)
                    if condition == "separate":
                        require(all(v[1] < 1e-10 for v in row["weights"].values()), "Alignment failed")
                    # A fixed seed-independent subcohort for the expensive price frontier.
                    curves = list(curve(p, seed, worlds[0])) if i < 128 else []
                    emit(
                        output,
                        dict(
                            source=kind,
                            index=i,
                            condition=condition,
                            problem=asdict(p),
                            worlds=worlds,
                            curve=curves,
                            **row,
                        ),
                    )
            print(kind, DESIGN["families"], "families")


if __name__ == "__main__":
    main()
