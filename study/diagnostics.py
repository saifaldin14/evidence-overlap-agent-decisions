"""Independent threshold identity and panel rule checks; exploratory, after the primary evaluation."""

import math
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations, product
from frontier import RAW, DESIGN, records, require


def twin_gap(plans: list[int], positive: int, resolve: int) -> Fraction:
    """Condition on the family and average over the uniform choice of minimal plan."""

    def covered(mask: int) -> int:
        return sum(plan & mask == plan for plan in plans)

    return Fraction(covered(positive) - covered(resolve), len(plans))


def panel_values(probs, first: int, budget: int) -> tuple[float, float]:
    """Optimal continuation conditional on buying a particular first panel."""
    u, v = probs[::2], probs[1::2]
    pos = neg = 0.0
    for alive in product((False, True), repeat=len(u)):
        mass = math.prod(p if ok else 1 - p for p, ok in zip(u, alive, strict=True))
        remaining = sorted((v[j] for j, ok in enumerate(alive) if ok and j != first), reverse=True)
        failure = (1 - v[first] if alive[first] else 1) * math.prod(
            1 - p for p in remaining[: budget - 1]
        )
        pos += mass * (1 - failure)
        if len(remaining) < budget:
            neg += mass * failure
    return pos, neg


def panel_choice(world: int, probs, first: int) -> int | None:
    if world >> (2 * first) & 3 == 3:
        return first
    eligible = [i for i in range(len(probs) // 2) if i != first and world >> (2 * i) & 1]
    if not eligible:
        return None
    second = max(eligible, key=lambda i: probs[2 * i + 1])
    return second if world >> (2 * second + 1) & 1 else None


def lookahead(rows):
    for domain in ("calendar", "shopping"):
        for n in (1, 2, 3):
            pool = [
                r
                for r in rows
                if r["domain"] == domain and r["split"] == "test" and len(r["options"]) == n
            ]
            if not pool:
                continue
            probs = pool[0]["probs"][: 2 * n]
            two = [panel_values(probs, i, 2) for i in range(n)]
            chosen = max(range(n), key=lambda i: round(two[i][0], 12))
            resolved = max(range(n), key=lambda i: round(sum(two[i]), 12))
            for i, (p, r) in enumerate(two):
                hits = sum(panel_choice(row["world"], probs, i) is not None for row in pool)
                yield domain, n, len(pool), i, p, r, hits, i == chosen, i == resolved


def threshold(folder=RAW):
    counts = Counter()
    for r in records(folder / "worlds.jsonl"):
        if (r["source"], r["condition"]) != ("threshold", "overlap"):
            continue
        p = r["problem"]
        probs = [Fraction(str(x)) for x in p["probs"]]
        k = p["plans"][0].bit_count()
        a, b = [q for q, c in p["queries"]]
        px = probs[(a & ~b).bit_length() - 1]
        pz = probs[(b & ~a).bit_length() - 1]
        pmf = Counter({0: Fraction(1)})
        for i, t in enumerate(probs):
            if a & b & (1 << i):
                pmf = Counter({h: (1 - t) * pmf[h] + t * pmf[h - 1] for h in range(len(pmf) + 1)})
        diff = (px - pz) * pmf[k - 1]
        dn = (pz - px) * pmf[k - 2]
        for j, val in enumerate((diff, dn)):
            require(
                abs(r["scores"][str(a)][j] - r["scores"][str(b)][j] - float(val)) < 1e-10,
                "Layer identity",
            )
        require(
            abs(float(diff)) < 1e-12 or (r["variants"]["complete"]["q"] == a) == (diff > 0),
            "Positive ordering",
        )
        counts["ties"] += diff + dn == 0 and diff != 0
        counts["strict"] += diff * (diff + dn) < 0
        counts["tie_loss"] += diff + dn == 0 and r["weights"]["1"][1] > 1e-10
        counts["same"] += diff == 0
    return counts


def panels(folder=RAW):
    seen = Counter()
    for r in records(folder / "transfer.jsonl"):
        if r["split"] != "test":
            continue
        n = len(r["options"])
        u, v = r["probs"][: 2 * n : 2], r["probs"][1 : 2 * n : 2]
        pos = [a * b for a, b in zip(u, v)]
        neg = [(1 - pos[i]) * math.prod(u[j] * -1 + 1 for j in range(n) if j != i) for i in range(n)]
        for m in ("complete", "resolve"):
            selected = max(range(n), key=lambda i: round(pos[i] + (neg[i] if m == "resolve" else 0), 12))
            one = next(a for a in r["arms"] if a["budget"] == 1 and a["method"] == m)
            require(
                one["query"] == [sum(1 << (2 * j) for j in range(n)) | (2 << (2 * selected))],
                "External panel mismatch",
            )
        seen[r["domain"]] += 1
    return seen


def paired_live(folder=RAW):
    output = {}
    for file in sorted(folder.glob("live-*.jsonl")):
        rows = list(records(file))
        for g in (False, True):
            for comparator in ("direct", "fixed"):

                def ok(m):
                    return {
                        r["key"]
                        for r in rows
                        if r["method"] == m and r["guard"] == g and r["outcome"] == "completed"
                    }

                a, b = ok("complete"), ok(comparator)
                output[(rows[0]["domain"], rows[0]["model"], g, comparator)] = (len(a - b), len(b - a))
    return output


def sweep(folder=RAW):
    """Post hoc, all equal-size, distinct panel pairs on external three-option cases."""
    from check import partition

    for domain in ("calendar", "shopping"):
        tasks = [
            r
            for r in records(folder / "transfer.jsonl")
            if r["domain"] == domain and r["split"] == "test" and len(r["options"]) == 3
        ]
        probs = tasks[0]["probs"]
        goals = (3, 12, 48)
        for width in (2, 3, 4, 5):
            menu = [q for q in range(64) if q.bit_count() == width]

            def commit(q, x):
                return any(x & q & a == a for a in goals)

            rate = {q: sum(commit(q, t["world"]) for t in tasks) for q in menu}
            labels = [commit(63, x) for x in range(64)]
            prior = {q: partition(labels, q, probs) for q in menu}
            # For this monotone DNF, certifying truth and witnessing a route agree.
            rows = []
            for pair in combinations(menu, 2):
                pos = max(pair, key=lambda q: round(prior[q][0], 12))
                both = max(pair, key=lambda q: round(sum(prior[q]), 12))
                rows.append((pos != both, rate[pos] - rate[both]))
            yield [
                domain.title(),
                width,
                len(tasks),
                len(rows),
                sum(a for a, b in rows),
                sum(b > 0 for a, b in rows),
                sum(b < 0 for a, b in rows),
                f"{100*sum(b for a,b in rows)/len(tasks)/len(rows):.3f}",
            ]


def trained_orders(folder=RAW):
    allrows = list(records(folder / "transfer.jsonl"))
    for d in ("calendar", "shopping"):
        for n in (1, 2, 3):
            cases = [r for r in allrows if r["domain"] == d and len(r["options"]) == n]
            if not cases:
                continue
            train = [r for r in cases if r["split"] == "train"]
            test = [r for r in cases if r["split"] == "test"]
            for b in (1, 2):

                def success(row, order):
                    return any((row["world"] >> (2 * i)) & 3 == 3 for i in order[:b])

                best = max(permutations(range(n)), key=lambda x: sum(success(r, x) for r in train))
                actual = sum(success(r, best) for r in test)
                policy = sum(
                    e["decision"] == "P"
                    for r in test
                    for e in r["arms"]
                    if e["budget"] == b and e["method"] == "complete"
                )
                yield [
                    d.title(),
                    n,
                    b,
                    len(train),
                    len(test),
                    "".join("ABC"[j] for j in best),
                    actual,
                    policy,
                ]


if __name__ == "__main__":
    print(threshold(), panels(), paired_live())
