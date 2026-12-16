"""Truth-table cross-checks use observation partitions rather than the controller."""

from fractions import Fraction
from itertools import combinations, product
from math import prod
from collections import Counter

from frontier import DESIGN, RAW, dump, emit, require


def partition(labels, mask, probs):
    cells = {}
    for world, label in enumerate(labels):
        vote = world & mask
        mass = prod(p if world >> i & 1 else 1 - p for i, p in enumerate(probs))
        if vote not in cells:
            cells[vote] = [set(), 0]
        cells[vote][0].add(bool(label))
        cells[vote][1] += mass
    return tuple(sum(w for s, w in cells.values() if s == {flag}) for flag in (True, False))


def antichains(n):
    def descend(start, menu):
        if menu:
            yield menu
        for x in range(start, 1 << n):
            if not any(x & y == y for y in menu):
                yield from descend(x + 1, menu + (x,))

    yield from descend(1, ())


def obstruction(menu):
    for a, b in combinations(menu, 2):
        if not a & b:
            continue
        bits = [1 << i for i in range((a | b).bit_length()) if (a | b) >> i & 1]
        for size in range(2, len(bits) + 1):
            for group in combinations(bits, size):
                if not any(sum(group) & m == sum(group) for m in menu):
                    x, z, *shared = group
                    return x, z, sum(shared) if shared else (a & b) & -(a & b)
        raise ValueError("Maximality violated")
    return None


def witness(menu, lam):
    o = obstruction(menu)
    if o is None:
        return None
    x, z, y = o
    n = max(menu).bit_length()
    t = float(lam / (1 + lam)) - 0.005
    probs = [
        (
            0.999999
            if 1 << i == x
            else 0.000001 if 1 << i == z else t ** (1 / y.bit_count()) if (1 << i) & y else 0.5
        )
        for i in range(n)
    ]
    labels = [int(bool(w & x)) + int(bool(w & z)) + int(w & y == y) >= 2 for w in range(1 << n)]
    table = [partition(labels, q, probs) for q in menu]
    p = max(v for v, _ in table)
    r = max(v + float(lam) * u for v, u in table)
    recovered = max(v for v, u in table if abs(v + float(lam) * u - r) < 1e-12)
    return {"xyz": o, "probs": probs, "gap": p - recovered}


def arbitrary():
    totals = Counter()
    for n in range(1, 4):
        for labels in product((False, True), repeat=1 << n):
            for probs in [(Fraction(1, 2),) * n, (Fraction(19, 20), Fraction(1, 20), Fraction(2, 5))[:n]]:
                counts = {q: partition(labels, q, probs) for q in range(1, 1 << n)}
                for menu in antichains(n):
                    for weight in DESIGN["weights"]:
                        lam = Fraction(weight)
                        best = max(counts[q][0] for q in menu)
                        score = max(counts[q][0] + lam * counts[q][1] for q in menu)
                        gap = best - min(
                            counts[q][0] for q in menu if counts[q][0] + lam * counts[q][1] == score
                        )
                        overlap = any(a & b for a, b in combinations(menu, 2))
                        require(0 <= gap <= lam / (1 + lam) and (not gap or overlap), "Counterexample")
                        totals[f"{'overlap' if overlap else 'separate'}_{'loss' if gap else 'tie'}"] += 1
    return totals


def main(folder=RAW):
    folder.mkdir(exist_ok=True)
    with (folder / "menus.jsonl").open("x") as f:
        for n in range(1, 6):
            for menu in antichains(n):
                for v in DESIGN["weights"]:
                    result = witness(menu, Fraction(v))
                    if result:
                        require(v / (1 + v) - 0.006 < result["gap"] <= v / (1 + v), "Separation failed")
                    emit(f, {"n": n, "menu": menu, "weight": v, "construct": result})
    dump(folder / "truth_checks.json", arbitrary())


if __name__ == "__main__":
    main()
