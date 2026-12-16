"""Data for the article's figures, computed from raw records or exactly from the theory."""

import json
import random
from collections import Counter
from fractions import Fraction
from statistics import fmean

from adaptive import Menu, solve
from adaptive_report import FOLDER, ORDER
from frontier import RAW, records

SHORT = {
    "one_call_overlap": "Overlap",
    "one_call_separate": "Separate",
    "priced_adaptive": "Hub",
    "priced_fixed_plan": "Fixed plan",
    "three_checks": "Three checks",
}
WEIGHTS = [Fraction(2) ** Fraction(k, 2) for k in range(-8, 9)]
CROSS = Menu(((3, 1), (6, 1)), 1, 3)
SINGLES = Menu(((1, 1), (2, 1), (4, 1)), 2, 4)
TABLE = {(0, 0, 0): 1, (1, 0, 0): 1, (0, 1, 0): 1, (0, 1, 1): 1, (1, 0, 1): 0, (1, 1, 1): 0}
GADGET = [TABLE.get((w & 1, w >> 1 & 1, w >> 2 & 1), w >> 3 & 1) for w in range(16)]
MAJORITY = [int(bin(w & 7).count("1") >= 2) for w in range(8)]


def pp(x):
    return f"{100 * float(x):.2f}"


def logs():
    return [json.loads(p.read_text()) for p in sorted(FOLDER.glob("llm-*.json"))]


def dots(report):
    """Every seed's completion gap on each designed interface."""
    tab = {r["environment"]: r for r in records(FOLDER / "tabular-designed.jsonl")}
    runs = logs()
    rng = random.Random(7)
    predicted, tabular, frozen, shuffled, blind = [], [], [], [], []
    from environments import build

    for i, name in enumerate(ORDER):
        r = tab[name]
        predicted.append(
            [i, pp(Fraction(r["best_completion"]) - Fraction(r["resolution_optimum_completion"]))]
        )
        blind_top, _, blind_low = build(name).blind()
        blind.append([f"{i + 0.12:.2f}", pp(blind_top - blind_low)])
        for c, s in zip(r["completion"], r["resolution"]):
            tabular.append(
                [f"{i - 0.22 + rng.uniform(-0.07, 0.07):.3f}", pp(Fraction(c[0]) - Fraction(s[0]))]
            )
        for flag, out, shift in ((False, frozen, 0.12), (True, shuffled, 0.30)):
            comp = {
                d["seed"]: d
                for d in runs
                if d["kind"] == "completion" and d.get("shuffled", False) == flag
            }
            res = {
                d["seed"]: d
                for d in runs
                if d["kind"] == "resolution" and d.get("shuffled", False) == flag
            }
            for k, seed in enumerate(sorted(comp)):
                gap = Fraction(comp[seed]["evaluation"][name]["completion"]) - Fraction(
                    res[seed]["evaluation"][name]["completion"]
                )
                out.append([f"{i + shift + 0.05 * (k - 1):.3f}", pp(gap)])
    report.table("fig_dots_pred", "x & y", "rr", predicted)
    report.table("fig_dots_tab", "x & y", "rr", tabular)
    report.table("fig_dots_llm", "x & y", "rr", frozen)
    report.table("fig_dots_rand", "x & y", "rr", shuffled)
    report.table("fig_dots_blind", "x & y", "rr", blind)


def census(report):
    rows = list(records(FOLDER / "census.jsonl"))
    tools = []
    for m in range(1, 7):
        row = [m]
        for b in (1, 2, 3):
            sub = [
                r for r in rows if r["family"] == "unit" and r["budget"] == b and len(r["queries"]) == m
            ]
            row.append(f"{100 * sum(r['status'] == 'conflict' for r in sub) / len(sub):.1f}")
        row.append(sum(r["family"] == "unit" and len(r["queries"]) == m for r in rows) // 3)
        tools.append(row)
    report.table("fig_tools", "Tools & K1 & K2 & K3 & Menus", "rrrrr", tools)
    priced = []
    for b in range(1, 7):
        sub = [r for r in rows if r["family"] == "priced" and r["budget"] == b]
        c = Counter((r["status"], r["reason"]) for r in sub)
        share = [100 * c[k] / len(sub) for k in (("aligned", "separation"), ("aligned", "hub"))]
        conflict = 100 * sum(v for (s, _), v in c.items() if s == "conflict") / len(sub)
        opened = 100 * sum(v for (s, _), v in c.items() if s == "open") / len(sub)
        priced.append([b, len(sub)] + [f"{x:.1f}" for x in (*share, conflict, opened)])
    report.table("fig_priced", "Budget & n & Separate & Addable & Conflict & Open", "rrrrrr", priced)
    peak = max(tools, key=lambda r: float(r[2]))
    report.numbers["CensusPeakTwoTools"] = peak[0]
    report.numbers["CensusPeakTwoShare"] = peak[2]
    one = [r for r in rows if r["family"] == "unit"]
    for b, word in zip((1, 2, 3), ("One", "Two", "Three")):
        sub = [r for r in one if r["budget"] == b]
        report.numbers[f"CensusConflict{word}"] = (
            f"{100 * sum(r['status'] == 'conflict' for r in sub) / len(sub):.1f}"
        )
    best = max(priced, key=lambda r: float(r[4]))
    report.numbers["PricedPeakBudget"] = best[0]
    report.numbers["PricedPeakShare"] = best[4]


def bounds(report):
    """Exact losses of both constructions against the refusal weight, and convergence in epsilon."""
    eps = Fraction(1, 10**4)
    rows = []
    for lam in WEIGHTS:
        sup = lam / (1 + lam)
        out = [f"{float(lam):.4f}", pp(sup)]
        for share in (Fraction(3, 4), Fraction(19, 20)):
            _, top, low, _ = solve(CROSS, MAJORITY, [1 - eps, share * sup, eps], lam)
            out.append(pp(top - low))
        best = max(
            solve(
                SINGLES, GADGET, [Fraction(k, 100), Fraction(1, 2), Fraction(k, 100), Fraction(1, 2)], lam
            )[1]
            - solve(
                SINGLES, GADGET, [Fraction(k, 100), Fraction(1, 2), Fraction(k, 100), Fraction(1, 2)], lam
            )[2]
            for k in range(51, 100)
        )
        out.append(pp(best))
        rows.append(out)
    report.table("fig_bounds", "Weight & Supremum & Majority75 & Majority95 & Table", "rrrrr", rows)
    unit = rows[WEIGHTS.index(Fraction(1))]
    report.numbers["BoundMajorityAtOne"] = unit[3]
    report.numbers["BoundTableAtOne"] = unit[4]
    report.numbers["BoundTableMax"] = max((r[4] for r in rows), key=float)
    conv = []
    for k in range(2, 13):
        e = Fraction(1, 2**k)
        row = [f"{float(e):.6g}"]
        for lam in (Fraction(1, 4), Fraction(1), Fraction(4)):
            q = Fraction(19, 20) * lam / (1 + lam)
            _, top, low, _ = solve(CROSS, MAJORITY, [1 - e, q, e], lam)
            row += [pp(top - low), pp(q)]
        conv.append(row)
    report.table("fig_eps", "Eps & L025 & Q025 & L1 & Q1 & L4 & Q4", "rrrrrrr", conv)


def layers(report):
    """Exact completion loss against the weighted layer ratio, one file per refusal weight."""
    tags = {"0.25": "025", "1": "1", "4": "4"}
    data = {w: [] for w in tags}
    for r in records(RAW / "worlds.jsonl"):
        if (r["source"], r["condition"]) != ("threshold", "overlap"):
            continue
        p = r["problem"]
        probs = [Fraction(str(x)) for x in p["probs"]]
        k = p["plans"][0].bit_count()
        a, b = [q for q, _ in p["queries"]]
        pmf = Counter({0: Fraction(1)})
        for i, t in enumerate(probs):
            if a & b & (1 << i):
                pmf = Counter({h: (1 - t) * pmf[h] + t * pmf[h - 1] for h in range(len(pmf) + 1)})
        px, pz = probs[(a & ~b).bit_length() - 1], probs[(b & ~a).bit_length() - 1]
        if pmf[k - 1] == 0 or pmf[k - 2] == 0 or px == pz:
            continue
        for w in tags:
            ratio = Fraction(w) * pmf[k - 2] / pmf[k - 1]
            data[w].append((float(ratio), r["weights"][w][1]))
    for w, tag in tags.items():
        pts = data[w]
        report.table(f"fig_layers_{tag}", "Ratio & Loss", "rr", [[f"{x:.5g}", pp(y)] for x, y in pts])
        word = {"025": "Quarter", "1": "One", "4": "Four"}[tag]
        report.numbers[f"Layer{word}Above"] = sum(x > 1 for x, _ in pts)
        report.numbers[f"Layer{word}Reversed"] = sum(x > 1 and y > 1e-10 for x, y in pts)
        report.numbers[f"Layer{word}Below"] = sum(x < 1 and y > 1e-10 for x, y in pts)
    report.numbers["LayerPlotted"] = len(data["1"])


def curves(report):
    runs = [d for d in logs() if d["kind"] != "base" and not d.get("shuffled")]
    steps = len(runs[0]["curve"])
    head, rows = ["Step"], []
    order = sorted(runs, key=lambda d: (d["kind"], d["seed"]))
    for d in order:
        for j, _ in enumerate(ORDER):
            head.append(f"{d['kind'][0].upper()}{d['seed']}E{j}")
    for step in range(steps):
        row = [step]
        for d in order:
            row += [pp(d["curve"][step]["exact"][name][0]) for name in ORDER]
        rows.append(row)
    report.table("fig_seeds", " & ".join(head), "r" * len(head), rows)
    from environments import build

    for j, name in enumerate(ORDER):
        top, low = build(name).predicted()
        report.numbers[f"OptC{'ABCDE'[j]}"] = pp(top)
        report.numbers[f"OptR{'ABCDE'[j]}"] = pp(low)


def save(report):
    dots(report)
    census(report)
    bounds(report)
    layers(report)
    curves(report)
