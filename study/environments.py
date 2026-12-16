"""Matched tool interfaces from adaptive-design.json, with exact evaluation of deterministic policies."""

import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from adaptive import Menu, plans, solve, solve_fixed
from frontier import require, sha

ROOT = Path(__file__).resolve().parent
DESIGN_HASH = "71c3bf2863f0b506831e4ead912210c2f24d97d1e1bf7c1923a0c7ed276fe80f"
require(
    sha(ROOT / "adaptive-design.json") == DESIGN_HASH,
    "Adaptive design changed",
)
SPEC = json.loads((ROOT / "adaptive-design.json").read_text())
N = 4


def majority(w: int) -> int:
    return int((w & 1 > 0) + (w & 2 > 0) + (w & 4 > 0) >= 2)


HUB = {(0, 0, 0): 1, (1, 0, 0): 1, (0, 1, 0): 1, (0, 1, 1): 1, (1, 0, 1): 0, (1, 1, 1): 0}


def hub_gadget(w: int) -> int:
    key = (int(w & 1 > 0), int(w & 2 > 0), int(w & 4 > 0))
    return HUB.get(key, int(w & 8 > 0))


TASKS = {"majority": [majority(w) for w in range(16)], "hub_gadget": [hub_gadget(w) for w in range(16)]}


@dataclass(frozen=True)
class Environment:
    name: str
    task_name: str
    menu: Menu
    task: tuple
    prior: tuple
    adaptive: bool

    def actions(self, used: frozenset, seen: int) -> list:
        """Adaptive: unread affordable queries revealing something new. Fixed: maximal plans at the root."""
        if not self.adaptive:
            if used:
                return []
            table = [(p, u) for p, u, _ in plans(self.menu) if p]
            return sorted(
                (p for p, u in table if not any(p < q for q, _ in table)), key=lambda p: sorted(p)
            )
        left = self.menu.budget - sum(self.menu.queries[i][1] for i in used)
        return [
            i for i, (q, c) in enumerate(self.menu.queries) if i not in used and c <= left and q & ~seen
        ]

    def decision(self, seen: int, yes: int) -> str:
        vals = {self.task[w] for w in range(1 << N) if w & seen == yes}
        return "P" if vals == {1} else "R" if vals == {0} else "D"

    def reveal(self, action) -> tuple[frozenset, int]:
        chosen = frozenset(action) if not self.adaptive else frozenset([action])
        mask = 0
        for i in chosen:
            mask |= self.menu.queries[i][0]
        return chosen, mask

    def mass(self, w: int) -> Fraction:
        m = Fraction(1)
        for i, p in enumerate(self.prior):
            m *= p if w >> i & 1 else 1 - p
        return m

    def run(self, policy, world: int) -> str:
        used, seen, yes = frozenset(), 0, 0
        while True:
            if self.decision(seen, yes) != "D":
                break
            options = self.actions(used, seen)
            if not options:
                break
            chosen, mask = self.reveal(policy(self, used, seen, yes, options))
            used, seen = used | chosen, seen | mask
            yes = world & seen
        return self.decision(seen, yes)

    def evaluate(self, policy) -> tuple[Fraction, Fraction]:
        """Exact completion and refusal probabilities of a deterministic policy."""
        out = {"P": Fraction(0), "R": Fraction(0), "D": Fraction(0)}
        for w in range(1 << N):
            out[self.run(policy, w)] += self.mass(w)
        return out["P"], out["R"]

    def blind_sequences(self, used=frozenset(), seen=0):
        """Action sequences an agent can follow without looking at answers (options depend only on calls)."""
        yield ()
        if used and not self.adaptive:
            return
        for option in self.actions(used, seen):
            chosen, mask = self.reveal(option)
            for rest in self.blind_sequences(used | chosen, seen | mask):
                yield (option, *rest)

    def blind(self, lam=Fraction(1)) -> tuple[Fraction, Fraction, Fraction]:
        """Exact optimum over answer-blind policies: (best completion, best weighted value, least completion
        among weighted-optimal answer-blind policies). Post hoc comparison; not part of the frozen design.
        """
        scores = []
        for seq in set(self.blind_sequences()):

            def policy(env, used, seen, yes, options, seq=seq):
                k = len(used) if env.adaptive else 0
                return seq[k] if k < len(seq) and seq[k] in options else options[0]

            p, r = self.evaluate(policy)
            scores.append((p + lam * r, p))
        top = max(v for v, _ in scores)
        return max(p for _, p in scores), top, min(p for v, p in scores if v == top)

    def predicted(self, lam=Fraction(1)) -> tuple[Fraction, Fraction]:
        """Best completion and least completion among weighted-optimal policies."""
        if self.adaptive:
            _, top, low, _ = solve(self.menu, list(self.task), list(self.prior), lam)
        else:
            _, top, low = solve_fixed(self.menu, list(self.task), list(self.prior), lam)
        return top, low


def build(name: str, task=None, prior=None) -> Environment:
    e = SPEC["environments"][name]
    menu = Menu(tuple(tuple(q) for q in e["queries"]), e["budget"], N)
    task = tuple(TASKS[e["task"]] if task is None else task)
    if prior is None:
        prior = tuple(Fraction(x) for x in SPEC[e["task"]]["prior"])
    env = Environment(name, e["task"], menu, task, tuple(prior), e["adaptive"])
    return env


ENVIRONMENTS = list(SPEC["environments"])
