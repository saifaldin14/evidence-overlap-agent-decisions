"""Sample-based tabular agents trained with completion or resolution reward on matched interfaces."""

import random
import sys
from fractions import Fraction
from pathlib import Path

from adaptive import solve, solve_fixed
from environments import ENVIRONMENTS, SPEC, build
from frontier import RAW, emit

EPISODES = 20000
SEEDS = (1, 2)


def instances(count=100, seed=4242):
    rng = random.Random(seed)
    for index in range(count):
        outcome = [rng.choice(("valid", "invalid", "hidden")) for _ in range(8)]
        task = [
            1 if outcome[w & 7] == "valid" else 0 if outcome[w & 7] == "invalid" else int(w & 8 > 0)
            for w in range(16)
        ]
        prior = [Fraction(rng.randint(1, 9), 10) for _ in range(3)] + [Fraction(1, 2)]
        yield index, task, prior


def learn(env, kind, seed):
    rng = random.Random(seed)
    q, n = {}, {}
    decision, options_at = {}, {}

    def decide(seen, yes):
        if (seen, yes) not in decision:
            decision[(seen, yes)] = env.decision(seen, yes)
        return decision[(seen, yes)]

    def options(used, seen):
        if (used, seen) not in options_at:
            options_at[(used, seen)] = env.actions(used, seen)
        return options_at[(used, seen)]

    weights = [float(p) for p in env.prior]
    for episode in range(EPISODES):
        eps = 0.3 - 0.28 * episode / EPISODES
        world = sum(1 << i for i, p in enumerate(weights) if rng.random() < p)
        used, seen, yes, visits = frozenset(), 0, 0, []
        while decide(seen, yes) == "D":
            opts = options(used, seen)
            if not opts:
                break
            state = (used, seen, yes)
            if rng.random() < eps:
                k = rng.randrange(len(opts))
            else:
                values = [q.get((state, j), 0.0) for j in range(len(opts))]
                top = max(values)
                k = rng.choice([j for j, v in enumerate(values) if v == top])
            visits.append((state, k))
            chosen, mask = env.reveal(opts[k])
            used, seen = used | chosen, seen | mask
            yes = world & seen
        outcome = decide(seen, yes)
        r = 1.0 if outcome == "P" or (kind == "resolution" and outcome == "R") else 0.0
        for key in visits:
            n[key] = n.get(key, 0) + 1
            q[key] = q.get(key, 0.0) + (r - q.get(key, 0.0)) / n[key]

    def policy(env_, used, seen, yes, opts):
        values = [q.get(((used, seen, yes), j), 0.0) for j in range(len(opts))]
        return opts[values.index(max(values))]

    return env.evaluate(policy)


def main(folder=RAW / "adaptive"):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "tabular.jsonl").open("x") as out:
        for index, task, prior in instances():
            for name in ENVIRONMENTS:
                env = build(name, task, prior)
                if env.adaptive:
                    _, top, low, _ = solve(env.menu, task, prior, Fraction(1))
                    _, _, high, _ = solve(env.menu, task, prior, Fraction(1), tie="max")
                else:
                    _, top, low = solve_fixed(env.menu, task, prior, Fraction(1))
                    _, _, high = solve_fixed(env.menu, task, prior, Fraction(1), tie="max")
                row = {
                    "instance": index,
                    "environment": name,
                    "task": task,
                    "prior": [str(p) for p in prior],
                    "best_completion": str(top),
                    "resolution_optimum_completion": [str(low), str(high)],
                }
                for kind in ("completion", "resolution"):
                    row[kind] = [[str(x) for x in learn(env, kind, seed)] for seed in SEEDS]
                emit(out, row)
                out.flush()
            print(index, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else RAW / "adaptive")
