"""A second solution path using complete rows, partitions and a budgeted scenario tree."""

from collections import defaultdict, Counter
from functools import cache
from itertools import combinations, product
from math import prod, isclose
from pathlib import Path
import sys
from frontier import ROOT, RAW, DESIGN, code, load, records, require
from local_models import request


def close(a, b):
    require(isclose(a, b, abs_tol=1e-10), f"{a} differs from {b}")


def weights(ps):
    return [prod(p if x >> k & 1 else 1 - p for k, p in enumerate(ps)) for x in range(1 << len(ps))]


def cells(plans, ps):
    mass = weights(ps)
    goals = [{j for j, a in enumerate(plans) if x & a == a} for x in range(len(mass))]

    @cache
    def status(mask, bits):
        choices = [g for x, g in enumerate(goals) if x & mask == bits]
        return "P" if set.intersection(*choices) else "D" if any(choices) else "R"

    def summary(q):
        a = Counter()
        for x, w in enumerate(mass):
            a[status(q, x & q)] += w
        return (a["P"], a["R"])

    return mass, status, summary


def test_frontier(r, mass, status):
    p = r["problem"]
    allq = [(2, q) for q, _ in p["queries"]] + [(1, 1 << i) for i in range(len(p["probs"]))]

    @cache
    def tree(group, left, observed):
        if status(observed, observed & group[0]) == "P":
            return sum(mass[x] for x in group)
        v = 0
        for cost, mask in allq:
            if cost <= left and mask & ~observed:
                branch = defaultdict(list)
                for x in group:
                    branch[x & mask].append(x)
                v = max(v, sum(tree(tuple(g), left - cost, observed | mask) for g in branch.values()))
        return v

    for b, v in enumerate(r["curve"]):
        require(b == v["budget"], "Broken budget grid")
        reach = set()
        fixed = 0.0
        for k in range(b + 1):
            for chosen in combinations(allq, k):
                if sum(c for c, q in chosen) > b:
                    continue
                union = 0
                for c, q in chosen:
                    union |= q
                ok = {x for x in range(len(mass)) if status(union, x & union) == "P"}
                fixed = max(fixed, sum(mass[x] for x in ok))
                reach.update(ok)
        close(fixed, v["fixed"])
        close(sum(mass[x] for x in reach), v["hindsight"])
        close(tree(tuple(range(len(mass))), b, 0), v["adaptive"])
    tree.cache_clear()


def verify_worlds(folder):
    keys = set()
    for r in records(folder / "worlds.jsonl"):
        p = r["problem"]
        k = (r["source"], r["condition"], r["index"])
        require(k not in keys, "Duplicate family")
        keys.add(k)
        true, u, v = r["worlds"]
        require(
            (u ^ v).bit_count() == 1
            and any(u & a == a for a in p["plans"])
            and not any(v & a == a for a in p["plans"]),
            "Unmatched twin",
        )
        mass, status, table = cells(p["plans"], p["probs"])
        totals = {q: table(q) for q, _ in p["queries"]}
        for q, vals in totals.items():
            for old, new in zip(r["scores"][str(q)], vals, strict=True):
                close(old, new)
        a, b = totals
        disagreement = sum(
            mass[x] for x in range(len(mass)) if (status(a, x & a) == "D") != (status(b, x & b) == "D")
        )
        for w, (chosen, loss) in r["weights"].items():
            objective = {q: a + float(w) * b for q, (a, b) in totals.items()}
            close(objective[chosen], max(objective.values()))
            close(loss, max(a for a, b in totals.values()) - totals[chosen][0])
            require(
                loss <= disagreement * float(w) / (1 + float(w)) + 1e-10, "Weighted disagreement bound"
            )
            if k[1] == "separate":
                close(loss, 0)
        for method, arm in r["variants"].items():
            q = arm["q"]
            if method == "complete":
                close(totals[q][0], max(x[0] for x in totals.values()))
            if method == "resolve":
                close(sum(totals[q]), max(map(sum, totals.values())))
            for x, (d, plan) in zip(r["worlds"], arm["trials"], strict=True):
                require(d == status(q, x & q), "Wrong decision")
                require((d == "P") == bool(plan), "Missing selected plan")
                if plan:
                    require(plan in p["plans"] and plan & q & x == plan, "Unjustified witness")
        if r["curve"]:
            test_frontier(r, mass, status)
        status.cache_clear()
    require(
        keys == set(product(DESIGN["controlled"], DESIGN["conditions"], range(DESIGN["families"]))),
        "Missing family",
    )
    print("Verified independent family and budget calculations", len(keys))


def test_menus(folder):
    found = set()
    for r in records(folder / "menus.jsonl"):
        n, menu, lam = r["n"], tuple(r["menu"]), r["weight"]
        require((n, menu, lam) not in found, "Duplicate menu")
        found.add((n, menu, lam))
        overlap = any(a & b for a, b in combinations(menu, 2))
        require(overlap == bool(r["construct"]), "Obstruction mismatch")
        if not overlap:
            continue
        x, z, y = r["construct"]["xyz"]
        ps = r["construct"]["probs"]
        px, pz = ps[x.bit_length() - 1], ps[z.bit_length() - 1]
        values = []
        for q in menu:
            observed = prod(p for i, p in enumerate(ps) if (1 << i) & y & q)

            def maj(a, b, c):
                return a * b + a * c + b * c - 2 * a * b * c

            pos = maj(px if q & x else 0, pz if q & z else 0, observed if q & y == y else 0)
            neg = maj(1 - px if q & x else 0, 1 - pz if q & z else 0, 1 - observed)
            values.append((pos + lam * neg, pos))
        top = max(t for t, a in values)
        close(
            max(a for t, a in values) - max(a for t, a in values if abs(top - t) < 1e-12),
            r["construct"]["gap"],
        )
    # Dedekind numbers minus the empty family and the singleton empty bundle.
    require(
        len(found) == sum(n - 2 for n in (3, 6, 20, 168, 7581)) * len(DESIGN["weights"]), "Menu coverage"
    )
    print("Verified obstruction checks", len(found))


def external(folder):
    rows = {}
    split = {}
    for r in records(folder / "transfer.jsonl"):
        d, k = r["domain"], r["key"]
        require((d, k) not in rows, "Duplicate case")
        rows[d, k] = r
        require(split.setdefault((d, r["group"]), r["split"]) == r["split"], "Split leak")
        if "excluded" in r:
            continue
        if d == "shopping":
            bits = sum(
                (int(s >= 1 and a >= 4.8 and b <= 2) << i)
                for i, (s, a, b) in enumerate(r["metadata"]["items"])
            )
            require(bits == r["world"], "Wrong product facts")
        require(len(r["arms"]) == 24, "Missing method")
        n = len(r["options"])
        for arm in r["arms"]:
            seen = 0
            for q in arm["query"]:
                seen |= q
            ok = [j for j in range(n) if (seen & r["world"]) >> (2 * j) & 3 == 3]
            require(
                (arm["choice"] in ok if ok else arm["choice"] is None)
                and len(arm["query"]) == arm["spent"] <= arm["budget"],
                "Transfer trace",
            )
            require(bool(ok) == arm.get("effect", {}).get("valid", False), "State check")
    for d in ("calendar", "shopping"):
        train = [r for (dm, k), r in rows.items() if d == dm and r["split"] == "train"]
        for i in range(6):
            values = [(t["world"] >> i) & 1 for t in train if len(t["options"]) * 2 > i]
            close((1 + sum(values)) / (2 + len(values)), train[0]["probs"][i])
        require(
            all(r["probs"] == train[0]["probs"] for (dm, k), r in rows.items() if dm == d), "Prior drift"
        )
    return rows


def check_run(t, r):
    require(t["group"] == r["group"], "Live group differs from the source task")
    require(1 <= len(t["turns"]) <= 3, "Invalid turn count")
    mask = 0
    queries = []
    state = "turn-limit"
    n = len(r["options"])
    for idx, a in enumerate(t["turns"]):
        require(idx < 3 and state == "turn-limit", "Excess turns")
        require(a["seen"] == mask and a["yes"] == mask & r["world"], "Observation mismatch")
        msg, options = request(
            r["domain"], n, mask, a["yes"], queries, 2 - len(queries), t["guard"], t["method"]
        )
        require(a["menu"] == options and a["prompt_hash"] == code(msg), "Message mismatch")
        if "error" in a:
            state = "invalid"
            continue
        command = a["reply"]
        require(command in options, "Transport mismatch")
        if command == "defer":
            state = "deferred"
        elif command.startswith("commit"):
            idx = ord(command[-1]) - 65
            valid = ((mask & r["world"]) >> (2 * idx) & 3) == 3
            state = "completed" if valid else "unsupported"
            if valid:
                require(t["effect"]["valid"], "Incorrect effect")
                comparisons = [v["effect"] for v in r["arms"] if v["choice"] == idx]
                require(
                    not comparisons or all(x == t["effect"] for x in comparisons), "Inconsistent effect"
                )
        else:
            j = a["panel"]
            require(j not in queries and 0 <= j < n, "Unavailable query")
            if command != "read":
                require(command[-1] == chr(65 + j), "Wrong direct panel")
            else:
                choices = [q for q in range(n) if q not in queries]
                if t["method"] == "complete":

                    def score(k):
                        return round(
                            r["probs"][2 * k + 1]
                            * (
                                (mask == 0 and r["probs"][2 * k])
                                or int(bool(mask & r["world"] & (1 << (2 * k))))
                            ),
                            12,
                        )

                    require(j == max(choices, key=score), "Incorrect completion controller")
                else:
                    require(j == min(choices), "Incorrect fixed controller")
            queries.append(j)
            panel = (2 << (2 * j)) | sum(1 << (2 * k) for k in range(n))
            require(a["received"] == panel & r["world"], "Unexpected reply")
            mask |= panel
    require(state == t["outcome"] and len(queries) == t["reads"] <= 2, "Episode result mismatch")
    require((state == "completed") == bool(t["effect"]), "Unverified effect")


def verify_live(folder, rows):
    keys = set()
    selected = {(d, k) for (d, k), a in rows.items() if a["live"]}
    for f in folder.glob("live-*.jsonl"):
        for e in records(f):
            key = ((e["domain"], e["key"]), e["method"], e["model"], e["guard"])
            require(key not in keys, "Duplicated live episode")
            keys.add(key)
            check_run(e, rows[key[0]])
    require(
        len(selected) == 50
        and keys
        == set(product(selected, ("fixed", "direct", "complete"), DESIGN["runtime"], (True, False))),
        "Missing live episode",
    )
    print("Verified episode coverage and transition legality", len(keys))


def main(folder=RAW):
    verify_worlds(folder)
    test_menus(folder)
    verify_live(folder, external(folder))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else RAW)
