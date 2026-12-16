"""Post hoc multi-action witnesses and competing-set census, separate from the frozen classifier."""

from collections import Counter
from fractions import Fraction
from itertools import combinations

from adaptive import Menu, bits, certificate, classify, gadget, maximal_sets, plans, solve
from frontier import require
from prefix import pair_prefix


def action_witness(menu: Menu, lam: Fraction) -> tuple[list[int], list[Fraction]]:
    """Use both settings of a formal placeholder to mark ambiguity, then eliminate it."""
    require(
        not menu.hidden and all(c <= menu.budget for _, c in menu.queries),
        "Use the compact menu of individually affordable queries",
    )
    template = Menu(menu.queries, menu.budget, menu.n + 1)
    result = gadget(template, lam)
    if result is None:
        raise ValueError("Menu has no applicable constructive witness")
    table, prior = result
    info = classify(template)
    triple = info["xyz"] if info["reason"] == "majority" else info["triple"]
    block = info["rest"] | sum(triple)
    require(all(mask & block != block for _, mask, _ in plans(menu)), "Jointly visible block")
    placeholder = 1 << menu.n
    actions = [
        table[w] if table[w] == table[w | placeholder] else 2 + (w & block).bit_count() % 2
        for w in range(placeholder)
    ]
    return actions, prior[:-1]


def accessible(menu: Menu) -> tuple[Menu, list[int]]:
    """Remove individually unaffordable tools and pack accessible bits in their original order."""
    queries = tuple((m, c) for m, c in menu.queries if c <= menu.budget)
    coords = bits(Menu(queries, menu.budget, menu.n).revealed)
    packed = tuple((sum(1 << i for i, bit in enumerate(coords) if bit & m), c) for m, c in queries)
    return Menu(packed, menu.budget, len(coords)), coords


def compare_cells(original: Menu, table: list[int], coords: list[int], actions: list[int]) -> int:
    checked = 0
    for mask in {u for _, u, _ in plans(original)}:
        old, new = {}, {}
        for world, value in enumerate(table):
            old.setdefault(world & mask, set()).add(value)
        for world, action in enumerate(actions):
            key = sum(bit for i, bit in enumerate(coords) if world >> i & 1 and mask & bit)
            new.setdefault(key, set()).add(action)
        for key, values in old.items():
            verdict = "P" if values == {1} else "R" if values == {0} else "D"
            require(certificate(new[key]) == verdict, "Projected certificate changed")
            checked += 1
    return checked


def replay(original: Menu, row: dict) -> tuple[int, list[str]]:
    compact, coords = accessible(original)
    cells, losses = 0, []
    for lam in (Fraction(1, 4), Fraction(1), Fraction(4)):
        actions, prior = action_witness(compact, lam)
        if lam == 1:
            table, _ = gadget(original, lam)
            cells = compare_cells(original, table, coords, actions)
        _, top, high, _ = solve(compact, actions, prior, lam, tie="max")
        gap = top - high
        require(gap == Fraction(row["construction_loss"][str(lam)]) > 0, "Witness loss changed")
        losses.append(str(gap))
    return cells, losses


def structure(menu: Menu) -> tuple[str, bool]:
    maxima = maximal_sets(menu)
    if len(maxima) < 2:
        return ("one" if maxima else "none"), False
    pairs = [(a, b) for a, b in combinations(maxima, 2) if a & b]
    if not pairs:
        return "disjoint", False
    if len(maxima) == 2:
        return "two", False
    return "many", all(pair_prefix(menu, a, b) is not None for a, b in pairs)


def report(output, rows: list[dict], classified: list[dict]) -> None:
    groups, examples, witnesses = Counter(), [], []
    for i, (row, final) in enumerate(zip(rows, classified, strict=True)):
        menu = Menu(tuple(map(tuple, row["queries"])), row["budget"], 5)
        category, all_pairs = structure(menu)
        groups[row["family"], category, final["status"]] += 1
        if all_pairs and final["status"] == "conflict":
            examples.append([i, row["family"], len(maximal_sets(menu)), row["reason"]])
        if row["status"] == "conflict":
            count, losses = replay(menu, row)
            witnesses.append([i, row["family"], count, *losses])
    output.table(
        "fallback", "Index & Family & Cells & Gap 1/4 & Gap 1 & Gap 4", "rlrrrr", witnesses
    )
    output.table("pairwise", "Index & Family & Maxima & Witness", "rlrl", examples)
    output.numbers.update(
        FallbackMenus=len(witnesses),
        FallbackCells=sum(r[2] for r in witnesses),
        FallbackWeights=sum(len(r[3:]) for r in witnesses),
        PairwiseFalse=len(examples),
        PairwiseUnit=sum(row[1] == "unit" for row in examples),
        PairwisePriced=sum(row[1] == "priced" for row in examples),
    )
    strata = []
    for family in ("unit", "priced"):
        for category in ("none", "one", "disjoint", "two", "many"):
            counts = [groups[family, category, s] for s in ("aligned", "conflict", "open")]
            strata.append([family, category, sum(counts), *counts])
    output.table("strata", "Family & Maxima & Total & Aligned & Conflict & Open", "llrrrr", strata)
    priced_chart(output, groups)


def priced_chart(output, groups: Counter) -> None:
    chart = []
    for label, categories in (
        ("All", ("none", "one", "disjoint", "two", "many")),
        ("Multiple", ("disjoint", "two", "many")),
        ("Overlap", ("two", "many")),
        ("Two", ("two",)),
        ("Many", ("many",)),
    ):
        total = sum(n for (f, k, _), n in groups.items() if f == "priced" and k in categories)
        conflicts = sum(groups["priced", k, "conflict"] for k in categories)
        share = f"{100 * conflicts / total:.1f}"
        chart.append([len(chart), total, conflicts, share])
        output.numbers.update({f"Price{label}N": total, f"Price{label}Share": share})
    output.numbers.update(
        PriceNone=groups["priced", "none", "aligned"], PriceOne=groups["priced", "one", "aligned"]
    )
    output.table("fig_choice", "Row & Total & Conflict & Share", "rrrr", chart)
