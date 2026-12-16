"""Rebuild deterministic results and audit captured policies and executed effects."""

import argparse
import csv
from collections import Counter
import json
from itertools import product
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

import audit, audit_adaptive, census_adaptive, check, controlled, matched, tabular_designed, tabular_rl, transfer
from controls import reference
from diagnostics import panel_choice
from frontier import DESIGN, DATA, RAW, ROOT, answers, load, optimum, records, require, scores, sha
from precision import minimum, power
from report import Report, verify_tables
import redraw


def check_calendars():
    examples = load(DATA / "calendar.json")
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    for r in records(RAW / "transfer.jsonl"):
        if r["domain"] != "calendar":
            continue
        example = examples["calendar_scheduling_example_" + r["key"]]
        rows = (
            example["prompt_0shot"]
            .split("existing schedules for everyone")[-1]
            .split("\n\n")[0]
            .splitlines()[1:]
        )
        people = []
        for line in rows:
            current = None
            occupied = set()
            for token in re.finditer(r"(\w+day) during|(\d+):(\d+) to (\d+):(\d+)", line):
                if token[1]:
                    current = 48 * days.index(token[1])
                else:
                    occupied.update(
                        range(
                            current + 2 * int(token[2]) + int(token[3]) // 30,
                            current + 2 * int(token[4]) + int(token[5]) // 30,
                        )
                    )
            people.append(occupied)
        duration = round(float(example["duration"]) * 2)
        for i, slot in enumerate(r["options"]):
            window = set(range(slot, slot + duration))
            require(18 <= slot % 48 and slot % 48 + duration <= 34, "Out-of-hours start")
            require(all(not window & x for x in people[2:]), "Conflict on public calendars")
            for j in (0, 1):
                require(
                    bool(r["world"] & (1 << (2 * i + j))) == people[j].isdisjoint(window),
                    "Hidden calendar drift",
                )


def check_planning(output: Path):
    with (output / "planning.csv").open() as f:
        table = list(csv.DictReader(f))
    for domain in ("calendar", "shopping"):
        tasks, prior = transfer.load_tasks(domain)
        selected = {t.key: t for t in transfer.sample(tasks)}
        for file in RAW.glob(f"live-*-{domain}.jsonl"):
            for r in records(file):
                task = selected[r["key"]]
                require(r["domain"] == domain and task.group == r["group"], "Unexpected sample")
                if r["outcome"] == "completed":
                    j = "ABC".index(r["turns"][-1]["reply"][-1])
                    require(task.commit(j) == r["effect"], "Live action did not reproduce")
        for row in table:
            if row["Domain"].lower() != domain:
                continue
            pool = [t for t in tasks if t.split == "test" and len(t.options) == int(row["Options"])]
            require(len(pool) == int(row["Cases"]), "Planning cohort mismatch")
            p = transfer.problem(pool[0], prior)
            i = "ABC".index(row["First"])
            mask = p.queries[i][0]
            for weight, field in ((0, "Positive"), (1, "Total")):
                total = 0
                for yes, mass in answers(p, mask):
                    alternatives = [scores(p, mask, yes, q) for q, _ in p.queries]
                    total += mass * max(a + weight * b for a, b in alternatives)
                require(f"{100*total:.2f}" == row[field], "Continuation score mismatch")
            if row["P pick"] == "1":
                require(f"{100*optimum(p, 2):.2f}" == row["Positive"], "Suboptimal initial panel")
            successes = 0
            for t in pool:
                action = panel_choice(t.world, p.probs, i)
                if action is not None:
                    require(t.commit(action)["valid"], "Unverified planned action")
                    successes += 1
            require(successes == int(row["Hits"]), "Planning replay differs")


def check_matched():
    twins = {}
    for r in records(RAW / "matched.jsonl"):
        key = (r["domain"], r["key"], r["option"])
        twins.setdefault(key, []).append(r["goal_bits"])
        require(r["state"] == r["eligible"], "Wrong matched effect")
        for v in r["logic"].values():
            for step, result in enumerate(v["decisions"]):
                seen = [value for t, revision, value in v["reports"] if t <= step and revision == 1]
                target = (
                    "commit" if seen and all(seen) else "refuse" if seen and not any(seen) else "defer"
                )
                require(result == target, "Inconsistent uncertainty control")
    require(len(twins) == 50 and all(v == [1, 3] for v in twins.values()), "Twin loss")


def verify_precision():
    with (RAW / "precision.csv").open() as f:
        for row in csv.DictReader(f):
            d = float(row["discordance"])
            require(minimum(d) == int(row["minimum_families"]), "Power threshold mismatch")
            for n in (117, 120):
                value = power(n, d, float(row["target"]))
                require(math.isclose(value, float(row[f"power_{n}"])), "Power sensitivity mismatch")


def check_secondary(cases, labels, indices, tag, compare):
    """Reconstruct the two post hoc gains from observation partitions."""
    expectations = {"Coverage": [], "Refusal": []}
    for row in cases:
        problem = row["problem"]
        _, _, summarize = audit.cells(problem["plans"], problem["probs"])
        (p, r), (q, s) = (summarize(row["variants"][m]["q"]) for m in ("complete", "resolve"))
        expectations["Coverage"].append(q + s - p - r)
        expectations["Refusal"].append(s - r)
    for endpoint, bucket in (("Coverage", "PR"), ("Refusal", "R")):
        changes = np.array([int(b in bucket) - int(a in bucket) for a, b in labels])
        wins, losses = int(sum(changes == 1)), int(sum(changes == -1))
        n = wins + losses
        p = (
            sum(math.comb(n, i) for i in range(n + 1) if abs(2 * i - n) >= abs(wins - losses))
            / 2**n
        )
        lo, hi = np.percentile(changes[indices].mean(axis=1) * 100, [1.25, 98.75])
        key = tag + endpoint
        compare(key + "Wins", wins)
        compare(key + "Losses", losses)
        compare(key + "Prob", f"{p:.3g}")
        compare(key + "Delta", f"{100 * changes.mean():.2f}")
        compare(key + "Low", f"{lo:.2f}")
        compare(key + "High", f"{hi:.2f}")
        compare(key + "Expected", f"{100 * np.mean(expectations[endpoint]):.2f}")


def verify_predictive_ranges(output: Path) -> None:
    """Use the two threshold layers, independently of the report's world enumeration."""
    distributions = [np.ones(1), np.ones(1)]
    observed = [0, 0]
    for row in redraw.tasks():
        a, b = [row["variants"][m]["q"] for m in ("complete", "resolve")]
        if a == b:
            continue
        probs = row["problem"]["probs"]
        k = row["problem"]["plans"][0].bit_count()
        u, v = (probs[mask.bit_length() - 1] for mask in (a & ~b, b & ~a))
        layers = np.ones(1)
        for i, p in enumerate(probs):
            if (a & b) >> i & 1:
                layers = np.convolve(layers, [1 - p, p])
        x, z = u * (1 - v), v * (1 - u)
        c, d = layers[k - 1], layers[k - 2]
        for j, (loss, gain) in enumerate(((x*c + z*d, x*d + z*c), (z*c, x*c))):
            distributions[j] = np.convolve(distributions[j], [loss, 1 - gain - loss, gain])
        left, right = [(mask & row["worlds"][0]).bit_count() for mask in (a, b)]
        observed[0] += (right != k - 1) - (left != k - 1)
        observed[1] += (left >= k) - (right >= k)
    with (output / "redraw.csv").open() as f:
        for j, row in enumerate(csv.DictReader(f)):
            pmf = distributions[j]
            values = np.arange(len(pmf)) - len(pmf) // 2
            tail = pmf[values <= observed[j] if j == 0 else values >= observed[j]].sum()
            lo, hi = values[np.searchsorted(pmf.cumsum(), [0.025, 0.975])]
            expected = (str(observed[j]), f"{pmf @ values:.3f}", str(lo), str(hi), f"{tail:.8f}")
            require(tuple(row[k] for k in ("Observed", "Mean", "Low", "High", "Tail")) == expected,
                    f"Predictive distribution differs: {row['Endpoint']}")


def verify_values(output: Path):
    verify_predictive_ranges(output)
    with (output / "metrics.csv").open() as f:
        values = {r["metric"]: r["estimate"] for r in csv.DictReader(f)}

    def compare(key, v):
        require(str(v) == values[key], f"Display {key}: {v} != {values[key]}")

    for name in DESIGN["controlled"]:
        cases = [
            r
            for r in records(RAW / "worlds.jsonl")
            if r["source"] == name and r["condition"] == "overlap"
        ]
        diff = []
        labels = []
        for r in cases:
            p = r["problem"]
            w = r["worlds"][0]

            def verdict(m):
                mask = r["variants"][m]["q"]
                if any(plan & mask & w == plan for plan in p["plans"]):
                    return "P"
                if all(plan & mask & ~w for plan in p["plans"]):
                    return "R"
                return "D"

            a, b = verdict("complete"), verdict("resolve")
            labels.append(a + b)
            diff.append(int(a == "P") - int(b == "P"))
        wins, loss = diff.count(1), diff.count(-1)
        n = wins + loss
        prob = sum(math.comb(n, i) for i in range(n + 1) if abs(2 * i - n) >= abs(wins - loss)) / (2**n)
        rng = np.random.default_rng(DESIGN["seed"])
        idx = rng.integers(len(diff), size=(DESIGN["resamples"], len(diff)))
        samples = np.array(diff)[idx].sum(axis=1) * 100 / len(diff)
        lo, hi = np.percentile(samples, [1.25, 98.75])
        tag = name.title()
        check_secondary(cases, labels, idx, tag, compare)
        pairs = Counter(labels)
        for a, b in product("PRD", repeat=2):
            compare(tag + "Pair" + a + b, pairs[a + b])
        for i, suffix in enumerate("AB"):
            deferred = sum(n for pair, n in pairs.items() if pair[i] == "D")
            compare(tag + "Deferred" + suffix, deferred)
            compare(tag + "Resolved" + suffix, len(cases) - deferred)
        compare(tag + "FewerCompleted", sum(diff))
        compare(tag + "ExtraRefused", pairs["DR"] - pairs["RD"])
        compare(tag + "ExtraResolved", pairs["DR"] + pairs["DP"] - pairs["PD"] - pairs["RD"])
        compare(tag + "Win", wins)
        compare(tag + "Loss", loss)
        compare(tag + "Low", f"{lo:.2f}")
        compare(tag + "High", f"{hi:.2f}")
        compare(tag + "Delta", f"{100*(wins-loss)/len(diff):.2f}")
        txt = values[tag + "Prob"]
        if "times" in txt:
            num, exp = re.findall(r"[-.\d]+", txt)[::2]
            txt = num + "e" + exp
        require(abs(float(txt) - prob) <= max(0.005 * prob, 1e-15), "Incorrect exact p")
    live = [r for p in RAW.glob("live-*.jsonl") for r in records(p)]
    compare("Live", len(live))
    compare("Turns", sum(map(lambda r: len(r["turns"]), live)))
    for m, guard in product(DESIGN["runtime"], (True, False)):
        tag = ("Qwen" if m.startswith("qwen") else "Granite") + ("Constrained" if guard else "Open")
        selected = [r for r in live if r["model"] == m and r["guard"] == guard]
        compare(tag, sum(bool(r["effect"]) for r in selected))
        compare(tag + "Unsupported", sum(r["outcome"] == "unsupported" for r in selected))
    for dm in ("calendar", "shopping"):
        rows = [r for r in records(RAW / "transfer.jsonl") if r["domain"] == dm and r["split"] == "test"]
        compare(dm.title() + "N", len(rows))
        for arm, suffix in (("complete", "Positive"), ("fixed", "Fixed"), ("uniform", "Flat")):
            compare(
                dm.title() + suffix,
                sum(
                    e["decision"] == "P"
                    for r in rows
                    for e in r["arms"]
                    if e["budget"] == 2 and e["method"] == arm
                ),
            )


def main(quick: bool = False) -> None:
    subprocess.run([sys.executable, "-m", "unittest", "discover"], cwd=ROOT, check=True)
    with tempfile.TemporaryDirectory(prefix="evidence-") as folder:
        path = Path(folder)
        check.main(path)
        controlled.main(path)
        redraw.main(path)
        require(sha(path / "redraw.jsonl") == sha(RAW / "redraw.jsonl"), "Conditional redraw drift")
        transfer.main(path)
        matched.main(path)
        for fn in ("menus.jsonl", "truth_checks.json", "worlds.jsonl", "transfer.jsonl", "matched.jsonl"):
            require(sha(path / fn) == sha(RAW / fn), f"Deterministic rerun changed {fn}")
        if not quick:
            census_adaptive.main(path / "adaptive")
            tabular_rl.main(path / "adaptive")
            tabular_designed.main(path / "adaptive")
            for fn in ("census.jsonl", "tabular.jsonl", "tabular-designed.jsonl"):
                require(
                    sha(path / "adaptive" / fn) == sha(RAW / "adaptive" / fn),
                    f"Deterministic rerun changed {fn}",
                )
        require(
            json.loads(json.dumps(reference())) == load(RAW / "controls.json"),
            "Development controls differ",
        )
        audit.main()
        audit_adaptive.main()
        check_calendars()
        check_matched()
        verify_precision()
        built = path / "generated"
        Report(built).save()
        check_planning(built)
        verify_values(built)
        audit_adaptive.check_prefixes(built)
        audit_adaptive.check_contrasts(built)
        verify_tables(built)
    if quick:
        print("Audited archived adaptive census and tabular results without rerunning them.")
    else:
        print("Regenerated the adaptive census and tabular training results.")
    print("Verified recorded model policies and replayed tool effects. No new model inference.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Audit rather than rerun the adaptive census and tabular training",
    )
    main(quick=parser.parse_args().quick)
