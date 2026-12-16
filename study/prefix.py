"""Post hoc two-set analysis. The frozen classifier and its census remain unchanged."""

from fractions import Fraction
from math import prod

from adaptive import Menu, maximal_sets, plans, solve, solve_joint
from frontier import require


def two_sets(menu: Menu) -> tuple[int, int]:
    maxima = maximal_sets(menu)
    if len(maxima) != 2:
        raise ValueError("The prefix test requires exactly two maximal observable sets")
    return maxima[0], maxima[1]


def shared_prefix(menu: Menu) -> tuple[int, ...] | None:
    """Return query indices; an empty prefix suffices for disjoint sets."""
    left, right = two_sets(menu)
    return pair_prefix(menu, left, right)


def pair_prefix(menu: Menu, left: int, right: int) -> tuple[int, ...] | None:
    """A test for a particular pair, not an alignment criterion for larger families."""
    table = plans(menu)
    for prefix, mask, _ in table:
        if mask == left & right:
            continuations = {u for plan, u, _ in table if prefix <= plan}
            if left in continuations and right in continuations:
                return tuple(sorted(prefix))
    return None


def parity_blocks(menu: Menu) -> tuple[int, int, int]:
    left, right = two_sets(menu)
    shared = left & right
    require(shared != 0, "The parity construction requires overlapping maximal sets")
    return left ^ shared, shared, right ^ shared


def parity_task(menu: Menu) -> list[int]:
    blocks = parity_blocks(menu)
    return [
        int(sum((w & mask).bit_count() % 2 for mask in blocks) >= 2) for w in range(1 << menu.n)
    ]


def parity_witness(menu: Menu, lam: Fraction, eps: Fraction) -> tuple[list[int], list[Fraction]]:
    """Choose independent block parities; distribute mass uniformly within each class."""
    require(lam > 0 and 0 < eps < Fraction(1, 2), "Invalid parity witness parameters")
    blocks = parity_blocks(menu)
    probs = (1 - eps, 3 * lam / (4 * (1 + lam)), eps)
    class_size = 1 << (menu.n - 3)
    masses = [
        prod(p if (w & mask).bit_count() % 2 else 1 - p for mask, p in zip(blocks, probs))
        / class_size
        for w in range(1 << menu.n)
    ]
    return parity_task(menu), masses


def witness_gap(menu: Menu, lam: Fraction, aligned: bool) -> Fraction:
    eps = Fraction(1, 10**6)
    task, masses = parity_witness(menu, lam, eps)
    score, top, low, _ = solve_joint(menu, task, masses, lam)
    high = solve_joint(menu, task, masses, lam, tie="max")[2]
    q = 3 * lam / (4 * (1 + lam))
    expected = q * (1 - eps if aligned else eps)
    require(low == high == expected and top == q * (1 - eps), "Parity completion mismatch")
    require(score == expected + lam * (1 - q) * (1 - eps), "Parity score mismatch")
    return top - low


def independent_example(menu: Menu) -> dict[str, str]:
    """Product-prior example on the same menu as the archived search counterexample."""
    require(parity_blocks(menu) == (4, 3, 8), "Unexpected blocks for the priced example")
    prior = [Fraction(p, 10) for p in (4, 4, 9, 1)] + [Fraction(1, 2)] * (menu.n - 4)
    task = parity_task(menu)
    score, top, low, _ = solve(menu, task, prior, Fraction(1))
    require(solve(menu, task, prior, Fraction(1), tie="max")[2] == low, "Completion tie")
    return {
        "ParityTop": f"{float(top):.3f}",
        "ParityLow": f"{float(low):.3f}",
        "ParityScore": f"{float(score):.3f}",
        "ParityLoss": f"{float(100 * (top - low)):.1f}",
    }
