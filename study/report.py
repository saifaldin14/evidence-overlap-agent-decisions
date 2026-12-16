"""Recompute the published CSVs offline from the captured observations."""

import argparse
import csv
import math
import tempfile
from collections import Counter
from pathlib import Path
from statistics import fmean, median
import numpy as np

from frontier import RAW, ROOT, DESIGN, load, records, require, sha
from controls import pilot_counts
from precision import conditional, power, minimum
import adaptive_report
import figures
import redraw
from diagnostics import threshold, panels, paired_live, sweep, trained_orders, twin_gap, lookahead

METHODS = ("fixed", "random", "entropy", "uniform", "resolve", "complete")
NAMES = {
    "calendar": "Calendar",
    "shopping": "Shopping",
    "threshold": "Threshold",
    "portfolio": "Portfolio",
    "qwen3:1.7b": "Qwen",
    "granite3.3:2b": "Granite",
    "direct": "Direct",
    "complete": "Positive",
    "fixed": "Fixed",
}


def paired(d):
    a, b = d.count(1), d.count(-1)
    n = a + b
    prob = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(a, b) + 1)) / (1 << n))
    z = np.asarray(d, dtype=float)
    rng = np.random.default_rng(DESIGN["seed"])
    draws = np.concatenate([rng.choice(z, size=(100, len(d))).mean(axis=1) for _ in range(100)])
    require(len(draws) == DESIGN["resamples"], "wrong bootstrap size")
    tail = DESIGN["alpha_per_generator"] / 2
    low, high = np.quantile(draws, [tail, 1 - tail])
    return a, b, prob, low, high


def goal(row, method, i=0):
    return int(row["variants"][method]["trials"][i][1] is not None)


def decision_counts(rows: list[dict]) -> dict[str, int]:
    """Pair verdicts on the original sampled world, excluding the stress twins."""
    pairs = Counter()
    for row in rows:
        a, b = (row["variants"][m]["trials"][0][0] for m in ("complete", "resolve"))
        require(a in ("P", "R", "D") and b in ("P", "R", "D"), "Invalid sampled verdict")
        pairs[a + b] += 1
    counts = {"Pair" + a + b: pairs[a + b] for a in "PRD" for b in "PRD"}
    for i, suffix in enumerate("AB"):
        for verdict, name in (("P", "Completed"), ("R", "Ref"), ("D", "Deferred")):
            counts[name + suffix] = sum(n for pair, n in pairs.items() if pair[i] == verdict)
        counts["Resolved" + suffix] = len(rows) - counts["Deferred" + suffix]
    return {
        **counts,
        "ExtraResolved": counts["ResolvedB"] - counts["ResolvedA"],
        "ExtraRefused": counts["RefB"] - counts["RefA"],
        "FewerCompleted": counts["CompletedA"] - counts["CompletedB"],
    }


def verify_tables(actual: Path, expected: Path = ROOT.parent / "results") -> None:
    built = {p.name for p in actual.glob("*.csv")}
    published = {p.name for p in expected.glob("*.csv")}
    require(bool(published), f"No result tables in {expected}")
    require(built == published, f"Different result files: {sorted(built ^ published)}")
    for name in sorted(built):
        require(sha(actual / name) == sha(expected / name), f"Different results: {name}")
    print(f"Verified {len(built)} CSVs against the published results.")


def pp(x):
    return f"{100*x:.2f}"


def decision_effect(rows: list[dict], endpoint: str) -> dict:
    """Post hoc paired gain of resolution over completion on the original worlds."""
    require(endpoint in ("coverage", "refusal"), "Unknown secondary endpoint")

    def outcome(row, method):
        entry = row["variants"][method]
        verdict = entry["trials"][0][0]
        p, r = row["scores"][str(entry["q"])]
        return (verdict != "D", p + r) if endpoint == "coverage" else (verdict == "R", r)

    changes, expected = [], []
    for row in rows:
        a, ea = outcome(row, "complete")
        b, eb = outcome(row, "resolve")
        changes.append(b - a)
        expected.append(eb - ea)
    wins, losses, prob, low, high = paired(changes)
    return dict(
        Wins=wins,
        Losses=losses,
        Delta=pp(fmean(changes)),
        Low=pp(low),
        High=pp(high),
        Prob=prob,
        Expected=pp(fmean(expected)),
    )


class Report:
    def __init__(self, folder):
        folder.mkdir(exist_ok=True, parents=True)
        self.folder = folder
        self.numbers = {}

    def table(self, name, f, _widths, rows):
        data = list(rows)
        with (self.folder / f"{name}.csv").open("w", newline="") as file:
            csv.writer(file).writerows([f.split(" & "), *data])

    def controlled(self):
        all_cases = list(records(RAW / "worlds.jsonl"))
        results, main, sensitivity, price, secondary = [], [], [], [], []
        for s in DESIGN["controlled"]:
            label = NAMES[s]
            for cond in DESIGN["conditions"]:
                a = [r for r in all_cases if r["source"] == s and r["condition"] == cond]
                require(len(a) == DESIGN["families"], "Incomplete experiment")
                results.append([label, cond] + [sum(goal(r, m) for r in a) for m in METHODS])
                for w in DESIGN["weights"]:
                    gaps = [r["weights"][str(w)][1] for r in a]
                    sensitivity.append(
                        [label, cond, w, sum(x > 1e-10 for x in gaps), pp(fmean(gaps)), pp(max(gaps))]
                    )
                for budget in range(5):
                    v = [r["curve"][budget] for r in a if r["curve"]]
                    price.append(
                        [label, cond, budget]
                        + [pp(fmean(x[k] for x in v)) for k in ("fixed", "adaptive", "hindsight")]
                    )
                    if s == "portfolio" and cond == "separate" and budget == 3:
                        for k in ("fixed", "adaptive", "hindsight"):
                            self.numbers["Curve" + k.title()] = pp(fmean(x[k] for x in v))
                if cond == "separate":
                    continue
                delta = [goal(r, "complete") - goal(r, "resolve") for r in a]
                counts = decision_counts(a)
                require(counts["FewerCompleted"] == sum(delta), "Verdict and effect counts differ")
                for endpoint in ("coverage", "refusal"):
                    effect = decision_effect(a, endpoint)
                    secondary.append([label, endpoint, *effect.values()])
                    prefix = label + endpoint.title()
                    self.numbers.update({prefix + k: v for k, v in effect.items() if k != "Prob"})
                    self.numbers[prefix + "Prob"] = f"{effect['Prob']:.3g}"
                wins, loss, p, low, hi = paired(delta)
                twins = [goal(r, "complete", 1) - goal(r, "resolve", 1) for r in a]
                gaps = [
                    twin_gap(
                        r["problem"]["plans"],
                        r["variants"]["complete"]["q"],
                        r["variants"]["resolve"]["q"],
                    )
                    for r in a
                ]
                if s == "threshold":
                    require(not any(gaps), "Uniform threshold twins must tie in expectation")
                ptext = f"{p:.4f}" if p > 0.0001 else f"{p:.3g}"
                if "e" in ptext:
                    num, exp = ptext.split("e")
                    ptext = rf"${num}\times 10^{{{int(exp)}}}$"
                values = dict(
                    Win=wins,
                    Loss=loss,
                    Delta=pp(fmean(delta)),
                    Low=pp(low),
                    High=pp(hi),
                    Prob=ptext,
                    Expected=pp(fmean(r["weights"]["1"][1] for r in a)),
                    Strict=sum(r["weights"]["1"][1] > 1e-10 for r in a),
                    TwinPositive=sum(goal(r, "complete", 1) for r in a),
                    TwinResolve=sum(goal(r, "resolve", 1) for r in a),
                    TwinWins=twins.count(1),
                    TwinLosses=twins.count(-1),
                    TwinExpected=pp(fmean(gaps)),
                    Benefits=sum(goal(r, "complete") for r in a),
                    Base=sum(goal(r, "resolve") for r in a),
                    **counts,
                )
                self.numbers.update({label + k: v for k, v in values.items()})
                main.append(
                    [
                        label,
                        wins,
                        loss,
                        pp(fmean(delta)),
                        f"[{pp(low)}, {pp(hi)}]",
                        ptext,
                        values["Expected"],
                    ]
                )
        self.table(
            "baselines",
            "Generator & Menu & Fixed & Random & Entropy & Flat & Resolve & Positive",
            "llrrrrrr",
            results,
        )
        self.table(
            "paired", "Generator & Wins & Losses & Diff. & Interval & $p$ & Expected", "lrrrrrr", main
        )
        self.table(
            "coverage",
            "Generator & Endpoint & Wins & Losses & Delta & Low & High & Prob & Expected",
            "llrrrrrrr",
            secondary,
        )
        self.table(
            "sensitivity", r"Generator & Menu & $\lambda$ & Conflicts & Mean & Max", "llrrrr", sensitivity
        )
        self.table("prices", "Generator & Menu & Budget & Fixed & Adaptive & Hindsight", "llrrrr", price)
        self.numbers.update(
            Families=DESIGN["families"],
            Draws=DESIGN["resamples"],
            CurveN=sum(bool(r["curve"]) for r in all_cases) // 4,
            Power=pp(conditional(DESIGN["families"], 0.55)),
            Required=minimum(0.20),
        )
        menus = list(records(RAW / "menus.jsonl"))
        self.numbers.update(
            Menus=sum(x["weight"] == 1 for x in menus),
            Weighted=len(menus),
            Constructed=sum(bool(x["construct"]) and x["weight"] == 1 for x in menus),
            Small=sum(load(RAW / "truth_checks.json").values()),
        )
        self.numbers.update({"Pilot" + k: v for k, v in pilot_counts().items()})

    def transfer(self):
        domain = list(records(RAW / "transfer.jsonl"))
        metrics = []
        for d in ("calendar", "shopping"):
            test = [r for r in domain if r["domain"] == d and r["split"] == "test"]
            label = NAMES[d]
            self.numbers[label + "N"] = len(test)
            self.numbers[label + "Groups"] = len({r["group"] for r in test})
            self.numbers[label + "LiveFeasible"] = sum(
                r["live"] and any(r["world"] >> (2 * i) & 3 == 3 for i in range(len(r["options"])))
                for r in test
            )
            for b in range(4):
                valid = Counter()
                diffs = 0
                matched = 0
                for row in test:
                    arms = {e["method"]: e for e in row["arms"] if e["budget"] == b}
                    diffs += int(arms["complete"]["query"] != arms["resolve"]["query"])
                    for m, e in arms.items():
                        if e.get("effect", {}).get("valid"):
                            valid[m] += 1
                            if m == "complete" and e["effect"].get("matched_key"):
                                matched += 1
                metrics.append([label, b, len(test)] + [valid[m] for m in METHODS] + [diffs])
                if b == 2:
                    self.numbers[label + "Positive"] = valid["complete"]
                    self.numbers[label + "Fixed"] = valid["fixed"]
                    self.numbers[label + "Flat"] = valid["uniform"]
                    self.numbers[label + "Key"] = matched
                if b == 3:
                    self.numbers[label + "Feasible"] = valid["complete"]
        self.numbers["PanelMismatch"] = sum(row[-1] for row in metrics)
        planning = list(lookahead(domain))
        self.numbers["ChoiceSettings"] = sum(n > 1 and i == 0 for _, n, _, i, *_ in planning)
        self.numbers["PlanMismatch"] = sum(a and not b for *_, a, b in planning)
        for d in ("calendar", "shopping"):
            self.numbers[NAMES[d] + "Planned"] = sum(
                h for task, _, _, _, _, _, h, a, _ in planning if task == d and a
            )
        self.table(
            "planning",
            "Domain & Options & Cases & First & Positive & Refusal & Total & Hits & P pick & L pick",
            "lrrlrrrrcc",
            [
                [NAMES[d], n, count, "ABC"[i], pp(p), pp(r), pp(p + r), hits, int(a), int(b)]
                for d, n, count, i, p, r, hits, a, b in planning
            ],
        )
        self.table(
            "external",
            "Domain & Reads & Cases & Fixed & Random & Entropy & Flat & Resolve & Positive & Different",
            "lrrrrrrrrr",
            metrics,
        )
        control = load(RAW / "controls.json")
        self.numbers["Extra"] = sum(c["extra"][1] == 1 for c in control if "extra" in c)
        self.numbers["Checked"] = sum("extra" in c for c in control)

    def live(self):
        events = [r for f in sorted(RAW.glob("live-*.jsonl")) for r in records(f)]
        self.menu_pairs(events)
        smoke = list(records(RAW / "development.jsonl"))
        interface = list(records(RAW / "interface.jsonl"))
        self.numbers.update(
            Live=len(events),
            Turns=sum(len(t["turns"]) for t in events),
            Unsupported=sum(t["outcome"] == "unsupported" for t in events),
            Failures=sum(t["outcome"] in ("wrong-effect", "invalid", "turn-limit") for t in events),
            Smoke=len(smoke),
            CheckN=len(interface),
            PerCell=len(events) // 24,
        )
        values = []
        for m in DESIGN["runtime"]:
            model = NAMES[m]
            for rows, field in ((smoke, "Dev"), ([t for t in interface if t["guard"]], "Restricted")):
                second = [t for t in rows if t["model"] == m and t["variant"] == "B"]
                self.numbers[model + field] = sum(r["state"] == "complete" for r in second)
                self.numbers["RetryN"] = len(second)
            subset = [t for t in events if t["model"] == m]
            for g in (False, True):
                a = [t for t in subset if t["guard"] == g]
                name = model + ("Constrained" if g else "Open")
                self.numbers[name] = sum(t["outcome"] == "completed" for t in a)
                self.numbers[name + "Unsupported"] = sum(t["outcome"] == "unsupported" for t in a)
                self.numbers["ModelCells"] = len(a)
            for d in ("calendar", "shopping"):
                for method in ("direct", "fixed", "complete"):
                    pair = []
                    for g in (False, True):
                        rows = [
                            t
                            for t in subset
                            if t["domain"] == d and t["method"] == method and t["guard"] == g
                        ]
                        totals = Counter(t["outcome"] for t in rows)
                        after = sum(t["reads"] == 2 and t["outcome"] == "completed" for t in rows)
                        cost = median(sum(u.get("ns", 0) for u in t["turns"]) / 1e6 for t in rows)
                        pair.extend(
                            [totals["completed"], totals["unsupported"], totals["deferred"], after]
                        )
                        if g:
                            self.numbers[model + NAMES[d] + NAMES[method]] = totals["completed"]
                        values.append(
                            [
                                model,
                                NAMES[d],
                                NAMES[method],
                                "limited" if g else "open",
                                len(rows),
                                totals["completed"],
                                totals["unsupported"],
                                totals["deferred"],
                                after,
                                sum(r["reads"] for r in rows),
                                f"{cost:.1f}",
                            ]
                        )
        self.table(
            "live",
            "Model & Task & Read policy & Menu & $n$ & Done & Unsupported & Defer & After two & Reads & ms",
            "llllrrrrrrr",
            values,
        )
        condensed = [v[:3] + v[5:8] + w[5:8] for v, w in zip(values[::2], values[1::2], strict=True)]
        self.table(
            "models", "Model & Domain & Policy & Open & U & D & Limited & U & D", "lllrrrrrr", condensed
        )
        direct = [t for t in events if t["method"] == "direct" and t["guard"]]
        self.numbers["FirstA"] = sum(t["turns"][0].get("reply") == "read_A" for t in direct)
        self.numbers["DirectN"] = len(direct)

    def menu_pairs(self, events):
        def key(r):
            return r["domain"], r["model"], r["key"], r["method"]

        limited = {key(r): r["outcome"] for r in events if r["guard"]}
        pairs = Counter(
            (r["model"], r["domain"], r["outcome"], limited[key(r)]) for r in events if not r["guard"]
        )
        self.table(
            "transitions",
            "Model & Domain & Open & Limited & Attempts",
            "llllr",
            [[NAMES[m], NAMES[d], a, b, n] for (m, d, a, b), n in sorted(pairs.items())],
        )
        self.numbers["Recovered"] = sum(
            n for (_, _, a, b), n in pairs.items() if a == "unsupported" and b == "completed"
        )
        self.numbers["Withheld"] = sum(
            n for (_, _, a, b), n in pairs.items() if a == "unsupported" and b == "deferred"
        )
        self.numbers["LostCompletions"] = sum(
            n for (_, _, a, b), n in pairs.items() if a == "completed" and b != "completed"
        )

    def save(self):
        self.controlled()
        redraw.report(self)
        self.transfer()
        self.live()
        classified = adaptive_report.census(self)
        adaptive_report.tabular(self)
        adaptive_report.designed(self)
        adaptive_report.llm(self)
        figures.save(self, classified)
        panels()
        rates = threshold()
        self.numbers.update(
            LayerStrict=rates["strict"],
            TieLoss=rates["tie_loss"],
            LayerTies=rates["ties"],
            LayerEqual=rates["same"],
        )
        matched = list(records(RAW / "matched.jsonl"))
        self.numbers["MatchedPairs"] = len({(x["domain"], x["key"]) for x in matched})
        self.numbers["MatchedResponses"] = sum(len(t["logic"]) for t in matched)
        self.numbers["MatchedDelay"] = sum(
            x["logic"]["delayed"]["decisions"] == ["defer", "commit"] for x in matched
        )
        self.numbers["PairedLevel"] = f"{100*(1-DESIGN['alpha_per_generator']):.1f}"
        self.numbers["LiveHalf"] = f"{100*.98/(self.numbers['PerCell']+1.96**2)**.5:.1f}"
        self.numbers["TotalTest"] = self.numbers["CalendarN"] + self.numbers["ShoppingN"]
        self.numbers["ControlledN"] = len(
            {(r["source"], r["index"]) for r in records(RAW / "worlds.jsonl")}
        )
        self.numbers["Weights"] = len(DESIGN["weights"])
        self.table(
            "orders",
            "Domain & Options & Reads & Fit & Test & Order & Learned & Positive",
            "lrrrrlrr",
            trained_orders(),
        )
        for d in ("Calendar", "Shopping"):
            self.numbers[d + "Learned"] = sum(x[6] for x in trained_orders() if x[0] == d and x[2] == 2)
        self.table(
            "sweep", "Task & Width & Cases & Menus & Switch & Better & Worse & Diff.", "lrrrrrrr", sweep()
        )
        self.table(
            "plot",
            "Generator & Menu & Budget & Fixed & Adaptive & Hindsight",
            "llrrrr",
            [
                [
                    s,
                    menu,
                    b,
                    pp(fmean(t["fixed"] for t in subset)),
                    pp(fmean(t["adaptive"] for t in subset)),
                    pp(fmean(t["hindsight"] for t in subset)),
                ]
                for s, menu, b, subset in self.plot_points()
            ],
        )
        self.table(
            "contrasts",
            "Domain & Model & Menu & Comparator & Wins & Losses",
            "llllrr",
            [
                [NAMES[d], NAMES[m], "limited" if g else "open", NAMES[ref], w, l]
                for (d, m, g, ref), (w, l) in paired_live().items()
            ],
        )
        with (self.folder / "metrics.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["metric", "estimate"])
            writer.writerows(sorted(self.numbers.items()))

    def plot_points(self):
        selected = [
            r
            for r in records(RAW / "worlds.jsonl")
            if r["source"] == "portfolio" and r["condition"] == "separate" and r["curve"]
        ]
        for b in range(5):
            yield "Portfolio", "Separate", b, [r["curve"][b] for r in selected]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, help="Save a copy in a new directory")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = args.output or Path(tmp)
        if args.output:
            folder.mkdir(parents=True, exist_ok=False)
        Report(folder).save()
        verify_tables(folder)
