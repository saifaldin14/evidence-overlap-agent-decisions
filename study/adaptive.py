"""Budgeted adaptive evidence acquisition: structure, exact optima and the conflict constructions.

Facts are bits 0..n-1. A query is a (mask, cost) pair; facts covered by no query are never revealed.
A plan is an affordable set of queries. Each truth-table entry is zero for impossibility or the
positive identifier of the sole valid action in that world. The frozen witnesses use only 0 and 1.
"""

from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import combinations


@dataclass(frozen=True)
class Menu:
    queries: tuple[tuple[int, int], ...]
    budget: int
    n: int

    def __post_init__(self):
        if not self.queries or any(m <= 0 or m >> self.n or c <= 0 for m, c in self.queries):
            raise ValueError("Invalid query menu")
        if self.budget < 0:
            raise ValueError("Negative budget")

    @property
    def revealed(self) -> int:
        out = 0
        for m, _ in self.queries:
            out |= m
        return out

    @property
    def hidden(self) -> list[int]:
        return [1 << i for i in range(self.n) if not self.revealed >> i & 1]


def bits(mask: int) -> list[int]:
    return [1 << i for i in range(mask.bit_length()) if mask >> i & 1]


@cache
def plans(menu: Menu) -> tuple[tuple[frozenset, int, int], ...]:
    """Every affordable query set with its union and cost."""
    out = []
    for r in range(len(menu.queries) + 1):
        for chosen in combinations(range(len(menu.queries)), r):
            cost = sum(menu.queries[i][1] for i in chosen)
            if cost <= menu.budget:
                union = 0
                for i in chosen:
                    union |= menu.queries[i][0]
                out.append((frozenset(chosen), union, cost))
    return tuple(out)


def observable(menu: Menu, facts: int) -> bool:
    return any(facts & u == facts for _, u, _ in plans(menu))


def maximal_sets(menu: Menu) -> list[int]:
    unions = {u for _, u, _ in plans(menu) if u}
    return sorted(u for u in unions if not any(u != v and u & v == u for v in unions))


def separated(menu: Menu) -> bool:
    return all(not a & b for a, b in combinations(maximal_sets(menu), 2))


def reduce(menu: Menu) -> Menu:
    """Drop queries revealing a subset of another query at no lower cost; they never help."""
    kept = []
    for i, (m, c) in enumerate(menu.queries):
        if not any(
            j != i and m & m2 == m and c2 <= c and ((m2, c2) != (m, c) or j < i)
            for j, (m2, c2) in enumerate(menu.queries)
        ):
            kept.append((m, c))
    return Menu(tuple(sorted(kept)), menu.budget, menu.n)


def dominating(menu: Menu) -> list[int]:
    """Queries that can be added to every affordable plan."""
    feasible = {p for p, _, _ in plans(menu)}
    return [i for i in range(len(menu.queries)) if all(p | {i} in feasible for p in feasible)]


def after(menu: Menu, i: int) -> Menu | None:
    seen, cost = menu.queries[i]
    rest = tuple(sorted((m & ~seen, c) for j, (m, c) in enumerate(menu.queries) if j != i and m & ~seen))
    left = menu.budget - cost
    return Menu(rest, left, menu.n) if rest and left > 0 else None


def hub_aligned(menu: Menu | None) -> bool:
    """Sufficient condition: separation, or a dominating query whose residual is aligned."""
    if menu is None:
        return True
    menu = reduce(menu)
    if separated(menu):
        return True
    return any(hub_aligned(after(menu, i)) for i in dominating(menu))


def minimal_unobservable(menu: Menu) -> list[int]:
    pool = bits(menu.revealed)
    found = []
    for r in range(2, len(pool) + 1):
        for combo in combinations(pool, r):
            s = sum(combo)
            if not observable(menu, s) and all(observable(menu, s ^ b) for b in combo):
                found.append(s)
    return found


def is_hub(menu: Menu, s: int, t: int, u: int, rest: int = 0) -> bool:
    """Some prefix reveals s but neither t nor u and still completes rest|s|t or rest|s|u."""
    table = plans(menu)
    for prefix, seen, _ in table:
        if not seen & s or seen & (t | u):
            continue

        def completes(target):
            return any(prefix <= p and target & v == target for p, v, _ in table)

        if completes(rest | s | t) and completes(rest | s | u):
            return True
    return False


def classify(menu: Menu) -> dict:
    """Return the proved status. 'open' means neither sufficient nor constructive case applies."""
    menu = reduce(menu)
    if separated(menu):
        return {"status": "aligned", "reason": "separation"}
    if hub_aligned(menu):
        return {"status": "aligned", "reason": "hub"}
    if not menu.hidden:
        return {"status": "open", "reason": "no unrevealed fact"}
    for found in minimal_unobservable(menu):
        if found.bit_count() >= 3:
            a, b, c, *w = bits(found)
            rest = sum(w)
            hubs = [is_hub(menu, s, *(x for x in (a, b, c) if x != s), rest) for s in (a, b, c)]
            if all(hubs):
                return {"status": "conflict", "reason": "hub gadget", "triple": (a, b, c), "rest": rest}
            y = (a, b, c)[hubs.index(False)]
            x, z = (v for v in (a, b, c) if v != y)
            return {
                "status": "conflict",
                "reason": "majority",
                "xyz": (x, y, z),
                "rest": rest,
                "full": True,
            }
    for pair in minimal_unobservable(menu):
        x, z = bits(pair)
        for y in bits(menu.revealed & ~pair):
            if observable(menu, x | y) and observable(menu, y | z) and not is_hub(menu, y, x, z):
                return {
                    "status": "conflict",
                    "reason": "majority",
                    "xyz": (x, y, z),
                    "rest": 0,
                    "full": True,
                }
    return {"status": "open", "reason": "all bridges are hubs"}


def gadget(menu: Menu, lam, eps=Fraction(1, 10**6)) -> tuple[list[int], list] | None:
    """Task and prior from the constructive proof; None when no construction applies."""
    menu = reduce(menu)
    info = classify(menu)
    if info["status"] != "conflict":
        return None
    lam = Fraction(lam)
    h = menu.hidden[0]
    rest = info["rest"]
    probs = [Fraction(1, 2)] * menu.n
    for w in bits(rest):
        probs[w.bit_length() - 1] = 1 - eps
    if info["reason"] == "majority":
        x, y, z = info["xyz"]
        probs[x.bit_length() - 1] = 1 - eps
        probs[z.bit_length() - 1] = eps
        probs[y.bit_length() - 1] = Fraction(3, 4) * lam / (1 + lam)

        def core(world):
            return int(bool(world & x)) + int(bool(world & y)) + int(bool(world & z)) >= 2

    else:
        a, b, c = info["triple"]
        t = next(
            1 - Fraction(1, m)
            for m in range(3, 10**6)
            if 2 * lam * (1 - Fraction(1, m)) ** 2 > Fraction(5, 4) * Fraction(1, m)
        )
        probs[a.bit_length() - 1] = t
        probs[c.bit_length() - 1] = t
        table = {(0, 0, 0): 1, (1, 0, 0): 1, (0, 1, 0): 1, (0, 1, 1): 1, (1, 0, 1): 0, (1, 1, 1): 0}

        def core(world):
            key = (int(bool(world & a)), int(bool(world & b)), int(bool(world & c)))
            return table.get(key, int(bool(world & h)))

    task = [int(core(w)) if w & rest == rest else int(bool(w & h)) for w in range(1 << menu.n)]
    return task, probs


def certificate(labels: set[int]) -> str:
    """A cell must identify the same valid action everywhere, or rule out all actions."""
    if not labels:
        raise ValueError("Empty observation cell")
    if labels == {0}:
        return "R"
    return "P" if len(labels) == 1 else "D"


def solve(menu: Menu, task, probs, lam, tie="min"):
    """Exact optima over deterministic adaptive trees.

    Returns (best weighted value, best completion probability, least (tie="min") or greatest
    (tie="max") completion probability among trees maximizing the weighted value, and that tree's refusal
    probability).
    """
    n = menu.n
    one = type(probs[0])(1)
    mass = []
    for w in range(1 << n):
        m = one
        for i, p in enumerate(probs):
            m *= p if w >> i & 1 else one - p
        mass.append(m)
    return _solve_cells(menu, task, mass, lam, tie)


def solve_joint(
    menu: Menu, task: list[int], masses: list[Fraction], lam: Fraction, tie: str = "min"
) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    """Evaluate a full-support joint prior, including dependence within parity blocks."""
    if len(task) != 1 << menu.n or len(masses) != len(task):
        raise ValueError("Expected one outcome and probability for every world")
    if any(m <= 0 for m in masses) or sum(masses) != 1:
        raise ValueError("World probabilities must be positive and sum to one")
    return _solve_cells(menu, task, masses, lam, tie)


def _solve_cells(menu, task, mass, lam, tie):
    n = menu.n
    one = type(mass[0])(1)

    @cache
    def status(seen, yes):
        vals = {task[w] for w in range(1 << n) if w & seen == yes}
        return certificate(vals)

    @cache
    def cell(seen, yes):
        return sum(mass[w] for w in range(1 << n) if w & seen == yes)

    @cache
    def value(used, seen, yes, left):
        s = status(seen, yes)
        stop = (
            (one, one, one, 0 * one)
            if s == "P"
            else (lam * one, 0 * one, 0 * one, one) if s == "R" else (0 * one,) * 4
        )
        if s != "D":
            return stop
        options = [stop]
        total = cell(seen, yes)
        for i, (q, c) in enumerate(menu.queries):
            if used >> i & 1 or c > left or not q & ~seen:
                continue
            new = q & ~seen
            acc = [0 * one] * 4
            sub = new
            while True:
                weight = cell(seen | new, yes | sub)
                if weight:
                    child = value(used | 1 << i, seen | new, yes | sub, left - c)
                    acc = [a + weight / total * v for a, v in zip(acc, child)]
                if not sub:
                    break
                sub = (sub - 1) & new
            options.append(tuple(acc))
        best = max(o[0] for o in options)
        tol = 0 if isinstance(best, Fraction) else 1e-12
        ties = [o for o in options if o[0] >= best - tol]
        low = (min if tie == "min" else max)(ties, key=lambda o: o[2])
        return (best, max(o[1] for o in options), low[2], low[3])

    best, top, low, refusal = value(0, 0, 0, menu.budget)
    return best, top, low, refusal


def solve_fixed(menu: Menu, task, probs, lam, tie="min"):
    """Plans chosen before any answer arrives: (best weighted value, best completion, least completion
    among weighted optima)."""
    one = type(probs[0])(1)
    mass = []
    for w in range(1 << menu.n):
        m = one
        for i, p in enumerate(probs):
            m *= p if w >> i & 1 else one - p
        mass.append(m)
    scores = []
    for _, seen, _ in plans(menu):
        cells = {}
        for w in range(1 << menu.n):
            cells.setdefault(w & seen, []).append(w)
        pos = neg = 0
        for ws in cells.values():
            verdict = certificate({task[w] for w in ws})
            if verdict == "P":
                pos += sum(mass[w] for w in ws)
            elif verdict == "R":
                neg += sum(mass[w] for w in ws)
        scores.append((pos + lam * neg, pos))
    best = max(s for s, _ in scores)
    tol = 0 if isinstance(best, Fraction) else 1e-12
    pick = min if tie == "min" else max
    return best, max(p for _, p in scores), pick(p for s, p in scores if s >= best - tol)
