"""Independent checks of the adaptive census, tabular agents and language-model logs."""

import csv
import json
from collections import Counter
from fractions import Fraction
from functools import reduce as fold
from itertools import combinations, product
from operator import or_
from pathlib import Path

import agent_tasks as A
from adaptive import Menu, classify, reduce, solve_fixed
from environments import ENVIRONMENTS, build
from frontier import RAW, records, require

FOLDER = RAW / "adaptive"


def check_prefixes(folder: Path) -> None:
    """Intersect complete plans instead of searching over candidate first calls."""
    with (folder / "prefix.csv").open() as f:
        entries = list(csv.DictReader(f))
    by_id = {int(e["Index"]): e for e in entries}
    require(len(by_id) == len(entries), "Repeated two-set case")
    counts = Counter()
    false_pairs = set()
    strata = Counter()
    for i, r in enumerate(records(FOLDER / "census.jsonl")):
        queries = r["queries"]
        masks = {}
        for bits in product((0, 1), repeat=len(queries)):
            used = frozenset(j for j, present in enumerate(bits) if present)
            if sum(queries[j][1] for j in used) <= r["budget"]:
                masks[used] = fold(or_, (queries[j][0] for j in used), 0)
        maximal = {
            a for a in masks.values() if not any(a != b and a | b == b for b in masks.values())
        }
        status = r["status"]
        pairs = [(a, b) for a, b in combinations(maximal, 2) if a & b]
        if len(maximal) > 2 and pairs and status == "conflict":
            if all(
                any(
                    masks[x & y] == a & b
                    for x in masks
                    if masks[x] == a
                    for y in masks
                    if masks[y] == b
                )
                for a, b in pairs
            ):
                false_pairs.add(i)
        if len(maximal) == 2:
            entry = by_id.pop(i)
            a, b = sorted(maximal)
            require((int(entry["A"]), int(entry["B"])) == (a, b), f"Wrong maxima at {i}")
            left = [s for s, m in masks.items() if m == a]
            right = [s for s, m in masks.items() if m == b]
            feasible = any(masks[x & y] == a & b for x in left for y in right)
            status = "aligned" if feasible else "conflict"
            require(entry["Final"] == status and entry["Frozen"] == r["status"], f"Class at {i}")
            if feasible:
                text = entry["Prefix"]
                pre = frozenset() if text == "empty" else frozenset(map(int, text.split()))
                require(
                    masks[pre] == a & b and any(pre <= x & y for x in left for y in right),
                    f"Invalid prefix at {i}",
                )
            else:
                require(entry["Prefix"] == "none", f"Spurious prefix at {i}")
        counts[r["family"], status] += 1
        if maximal == {0}:
            group = "none"
        elif len(maximal) == 1:
            group = "one"
        elif not pairs:
            group = "disjoint"
        else:
            group = "two" if len(maximal) == 2 else "many"
        strata[r["family"], group, status] += 1
    require(not by_id, "Extra two-set records")
    with (folder / "pairwise.csv").open() as f:
        require({int(r["Index"]) for r in csv.DictReader(f)} == false_pairs, "Pairwise check")
    with (folder / "strata.csv").open() as f:
        for row in csv.DictReader(f):
            for label in ("Aligned", "Conflict", "Open"):
                require(
                    strata[row["Family"], row["Maxima"], label.lower()] == int(row[label]),
                    f"Incorrect stratum: {row}",
                )
    with (folder / "census.csv").open() as f:
        for row in csv.DictReader(f):
            for label in ("Aligned", "Conflict", "Open"):
                require(int(row[label]) == counts[row["Menus"].lower(), label.lower()], label)
    print("Verified shared prefixes and final census totals", len(entries))


def census():
    rows = list(records(FOLDER / "census.jsonl"))
    for r in rows:
        menu = Menu(tuple(tuple(q) for q in r["queries"]), r["budget"], 5)
        info = classify(menu)
        require((info["status"], info["reason"]) == (r["status"], r["reason"]), "Census class changed")
        if r["status"] == "conflict":
            require(
                all(Fraction(v) > 0 for v in r["construction_loss"].values()), "Construction without loss"
            )
        if r["status"] == "aligned":
            require(r["search_max_loss"] < 1e-9, "Counterexample to a proved alignment")
        if r["family"] == "unit":
            require(r["status"] != "open", "Unit-cost menu left unclassified")
    units = [r for r in rows if r["family"] == "unit"]
    require(len(units) == 166 * 3, "Unit-cost enumeration incomplete")
    print("Verified census classes and losses", len(rows))


def tabular():
    rows = list(records(FOLDER / "tabular.jsonl"))
    require(len(rows) == 100 * len(ENVIRONMENTS), "Tabular grid incomplete")
    for r in rows:
        env = build(r["environment"], r["task"], [Fraction(p) for p in r["prior"]])
        top, low = env.predicted()
        require(
            str(top) == r["best_completion"] and str(low) == r["resolution_optimum_completion"][0],
            "Exact gap",
        )
        for kind in ("completion", "resolution"):
            for p, rr in r[kind]:
                require(
                    Fraction(p) <= top and Fraction(p) + Fraction(rr) <= 1, "Impossible trained outcome"
                )
        if r["environment"] in ("one_call_separate", "priced_adaptive"):
            require(top == low, "Aligned interface with a predicted gap")
    print("Verified tabular exact predictions and bounds", len(rows))


def designed():
    for r in records(FOLDER / "tabular-designed.jsonl"):
        top, low = build(r["environment"]).predicted()
        require(
            (str(top), str(low)) == (r["best_completion"], r["resolution_optimum_completion"]),
            "Designed prediction",
        )
    print("Verified designed-interface predictions")


def language_models():
    count = 0
    for path in sorted(FOLDER.glob("llm-*.json")):
        log = json.loads(path.read_text())
        envs = {name: build(name) for name in ENVIRONMENTS}
        table = {}
        for name, entry in log["evaluation"].items():
            env = envs[name]
            listed = {(frozenset(s["used"]), s["seen"], s["yes"]): s["probs"] for s in entry["policy"]}
            require(set(listed) == set(A.states(env)), "Missing decision state")
            for st, probs in listed.items():
                require(
                    abs(sum(probs) - 1) < 1e-4 and len(probs) == len(env.actions(st[0], st[1])),
                    "Bad policy row",
                )
                table[(name, *st)] = probs
            p, r = env.evaluate(A.policy_from(table))
            require(
                (str(p), str(r)) == (entry["completion"], entry["refusal"]), "Greedy evaluation differs"
            )
            require(log["predicted"][name] == [str(x) for x in env.predicted()], "Prediction differs")
            stochastic = A.expected(env, table)
            require(
                all(abs(a - b) < 1e-5 for a, b in zip(stochastic, log["final_stochastic"][name])),
                "Stochastic value",
            )
        if log["kind"] != "base":
            require(len(log["curve"]) == 120, "Training length")
        count += 1
    kinds = {
        (json.loads(p.read_text())["kind"], json.loads(p.read_text()).get("shuffled", False))
        for p in FOLDER.glob("llm-*.json")
    }
    require(("completion", False) in kinds and ("resolution", False) in kinds, "Frozen runs missing")
    print("Verified language-model policies and exact evaluations", count)


def sampled_values(env, entry: dict) -> tuple[float, float]:
    """Independent check: propagate mass over observation cells, not individual worlds."""
    states = {(frozenset(s["used"]), s["seen"], s["yes"]): s["probs"] for s in entry["policy"]}
    work = [(frozenset(), 0, 0, 1.0)]
    totals = Counter()
    while work:
        used, seen, yes, mass = work.pop()
        verdict = env.decision(seen, yes)
        if (used, seen, yes) not in states:
            totals[verdict] += mass
            continue
        probs = states[used, seen, yes]
        for action, p in zip(env.actions(used, seen), probs, strict=True):
            calls, mask = env.reveal(action)
            new = [i for i in range(len(env.prior)) if (mask & ~seen) >> i & 1]
            for bits in product((0, 1), repeat=len(new)):
                answer, weight = yes, mass * p / sum(probs)
                for i, bit in zip(new, bits):
                    weight *= env.prior[i] if bit else 1 - env.prior[i]
                    answer |= bit << i
                work.append((used | calls, seen | mask, answer, weight))
    require(abs(sum(totals.values()) - 1) < 1e-10, "Missing terminal probability")
    return totals["P"], totals["R"]


def check_positions(folder: Path) -> None:
    """Check the first legal sequence by its final partition, independently of policy rollout."""
    with (folder / "position.csv").open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        name, kind = row["Interface"], row["Reward"]
        env = build(name)
        used, mask = frozenset(), 0
        while options := env.actions(used, mask):
            chosen, seen = env.reveal(options[0])
            used, mask = used | chosen, mask | seen
        mass = Counter()
        for w in range(len(env.task)):
            mass[env.decision(mask, mask & w)] += env.mass(w)
        pair = (str(mass["P"]), str(mass["R"]))
        require(pair == (row["First P"], row["First R"]), f"First plan: {name}")
        first = choices = matches = 0
        for seed in range(1, 4):
            entry = json.loads((FOLDER / f"llm-{kind}-{seed}.json").read_text())["evaluation"][name]
            matches += pair == (entry["completion"], entry["refusal"])
            for state in entry["policy"]:
                p = state["probs"]
                if len(p) > 1:
                    choices += 1
                    first += p[0] >= max(p[1:])
        expected = tuple(int(row[k]) for k in ("First choices", "Choices", "Matches"))
        require((first, choices, matches) == expected, f"Position baseline: {name} {kind}")


def check_contrasts(folder: Path) -> None:
    check_positions(folder)
    with (folder / "metrics.csv").open() as f:
        metrics = dict(list(csv.reader(f))[1:])
    with (folder / "policygap.csv").open() as f:
        rows = list(csv.reader(f))[1:]
    indexed = {(name, order, int(seed)): values for name, order, seed, *values in rows}
    require(len(indexed) == len(rows) == 6 * len(ENVIRONMENTS), "Incomplete seed contrasts")
    transitions = Counter()
    for name in ENVIRONMENTS:
        env = build(name)
        coverage, completion, _ = solve_fixed(env.menu, env.task, env.prior, Fraction(1))
        for order, suffix in (("fixed", ""), ("random", "-shuffled")):
            base = json.loads((FOLDER / f"llm-base-1{suffix}.json").read_text())["evaluation"][name]
            greedy_sum, weighted_sum = Fraction(0), 0.0
            for seed in range(1, 4):
                rates = []
                greedy = []
                for kind, best in (("completion", completion), ("resolution", coverage)):
                    path = FOLDER / f"llm-{kind}-{seed}{suffix}.json"
                    entry = json.loads(path.read_text())["evaluation"][name]
                    rates.extend(sampled_values(env, entry))
                    greedy.append(Fraction(entry["completion"]))
                    if order == "fixed":
                        fields = ("completion", "refusal") if kind == "resolution" else ("completion",)
                        scores = [sum(Fraction(e[k]) for k in fields) for e in (base, entry)]
                        hits = tuple(s == best for s in scores)
                        transitions[hits] += 1
                        if name == "one_call_overlap" and kind == "resolution":
                            change = 100 * (scores[0] - scores[1])
                            require(change == Fraction(metrics["OverlapRewardLoss"]), "Regression size")
                expected = [greedy[0] - greedy[1], rates[0] - rates[2], *rates]
                greedy_sum += expected[0]
                weighted_sum += expected[1]
                for shown, v in zip(indexed[name, order, seed], expected, strict=True):
                    require(abs(float(shown) - 100 * v) < 1e-8, f"Policy gap: {name}, {order}, {seed}")
            key = ("LlmRand" if suffix else "Llm") + name.title().replace("_", "")
            points = float(100 * greedy_sum / 3)
            require(metrics[key + "Gap"] == f"{points:.1f}", f"Rounded greedy gap: {key}")
            require(metrics[key + "GreedyGap"] == f"{points:.2f}", key)
            require(metrics[key + "SampledGap"] == f"{100 * weighted_sum / 3:.4f}", key)
    for pair, label in zip(product((True, False), repeat=2), ("Both", "Lost", "Gained", "Neither")):
        require(transitions[pair] == int(metrics["Blind" + label]), f"Attainment mismatch: {label}")
    require(transitions[True, True] + transitions[True, False] == int(metrics["BlindBaseHits"]), "Base")


def main():
    census()
    tabular()
    designed()
    language_models()


if __name__ == "__main__":
    main()
