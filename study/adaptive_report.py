"""Tables and numbers for the adaptive census, tabular agents and language-model fine-tuning."""

import json
from collections import Counter
from fractions import Fraction
from statistics import fmean

from frontier import RAW, records

FOLDER = RAW / "adaptive"
ORDER = ("one_call_overlap", "one_call_separate", "priced_adaptive", "priced_fixed_plan", "three_checks")
LABELS = {
    "one_call_overlap": "One call, overlap",
    "one_call_separate": "One call, separate",
    "priced_adaptive": "Priced, adaptive",
    "priced_fixed_plan": "Priced, fixed plan",
    "three_checks": "Three checks",
}


def pp(x):
    return f"{100 * float(x):.1f}"


def census(report):
    rows = list(records(FOLDER / "census.jsonl"))
    out = []
    for family in ("unit", "priced"):
        sub = [r for r in rows if r["family"] == family]
        count = Counter((r["status"], r["reason"]) for r in sub)
        loss = [
            Fraction(v) for r in sub if "construction_loss" in r for v in r["construction_loss"].values()
        ]
        search = [r["search_max_loss"] for r in sub if r["status"] == "aligned"]
        opened = [r for r in sub if r["status"] == "open"]
        out.append(
            [
                family.title(),
                len(sub),
                count[("aligned", "separation")],
                count[("aligned", "hub")],
                count[("conflict", "majority")],
                count[("conflict", "hub gadget")],
                len(opened),
                pp(min(loss)),
                f"{max(search):.0e}" if max(search) > 0 else "0",
            ]
        )
        tag = family.title()
        report.numbers.update(
            {
                f"Census{tag}": len(sub),
                f"Census{tag}Separate": count[("aligned", "separation")],
                f"Census{tag}Hub": count[("aligned", "hub")],
                f"Census{tag}Full": count[("conflict", "majority")],
                f"Census{tag}Table": count[("conflict", "hub gadget")],
                f"Census{tag}Open": len(opened),
                f"Census{tag}OpenConflict": sum(r["search_max_loss"] > 1e-9 for r in opened),
                f"Census{tag}MinLoss": pp(min(loss)),
            }
        )
    report.numbers["CensusHubCrossing"] = sum(
        r["reason"] == "hub" and not r["fixed_plans_separated"] for r in rows
    )
    report.numbers["PricedSingle"] = sum(r["family"] == "priced" and len(r["queries"]) == 1 for r in rows)
    report.numbers["OpenLoss"] = pp(
        max(r["search_max_loss"] for r in rows if r["family"] == "priced" and r["status"] == "open")
    )
    report.numbers["CensusAlignedMaxSearch"] = (
        f"{max(r['search_max_loss'] for r in rows if r['status'] == 'aligned'):.0e}"
    )
    report.table(
        "census",
        "Menus & $n$ & Separate & Addable & Full & Table & Open & Min loss & Max search",
        "lrrrrrrrr",
        out,
    )


def tabular(report):
    rows = list(records(FOLDER / "tabular.jsonl"))
    out = []
    for name in ORDER:
        sub = [r for r in rows if r["environment"] == name]
        predicted = [
            Fraction(r["best_completion"]) - Fraction(r["resolution_optimum_completion"][0]) for r in sub
        ]
        trained = [
            fmean(float(Fraction(c[0])) for c in r["completion"])
            - fmean(float(Fraction(c[0])) for c in r["resolution"])
            for r in sub
        ]
        shortfall = [
            float(Fraction(r["best_completion"])) - fmean(float(Fraction(c[0])) for c in r["completion"])
            for r in sub
        ]
        positive = [i for i, g in enumerate(predicted) if g > 0]
        out.append(
            [
                LABELS[name],
                len(sub),
                len(positive),
                f"{100 * fmean(predicted):.2f}",
                f"{100 * fmean(trained):.2f}",
                sum(abs(g) > 0.01 for g in trained),
                f"{max([abs(trained[i]) for i in range(len(sub)) if i not in positive] or [0]):.3f}",
                pp(fmean(shortfall)),
            ]
        )
        key = "".join(w.title() for w in name.split("_"))
        report.numbers[f"Tab{key}Positive"] = len(positive)
        report.numbers[f"Tab{key}Moved"] = sum(abs(g) > 0.01 for g in trained)
        report.numbers[f"Tab{key}Shortfall"] = pp(fmean(shortfall))
    report.numbers["TabInstances"] = len({r["instance"] for r in rows})
    report.table(
        "tabular",
        "Interface & $n$ & Exact $>0$ & Exact & Trained & $|$Trained$|>1$ & Max other & Shortfall",
        "lrrrrrrr",
        out,
    )


def designed(report):
    rows = []
    for r in records(FOLDER / "tabular-designed.jsonl"):
        comp = [Fraction(c[0]) for c in r["completion"]]
        res = [Fraction(c[0]) for c in r["resolution"]]
        top, low = Fraction(r["best_completion"]), Fraction(r["resolution_optimum_completion"])
        key = "".join(w.title() for w in r["environment"].split("_"))
        report.numbers[f"Designed{key}Gap"] = pp(fmean(map(float, comp)) - fmean(map(float, res)))
        report.numbers[f"Designed{key}Hits"] = sum(c == top for c in comp) + sum(x == low for x in res)
        rows.append(
            [
                LABELS[r["environment"]],
                pp(top),
                pp(low),
                pp(fmean(map(float, comp))),
                pp(fmean(map(float, res))),
                pp(fmean(map(float, comp)) - fmean(map(float, res))),
                f"{sum(c == top for c in comp)}/{len(comp)}",
                f"{sum(x == low for x in res)}/{len(res)}",
            ]
        )
    report.numbers["DesignedSeeds"] = len(comp)
    report.table(
        "designed",
        "Interface & Best & Resolve & Completion & Resolution & Gap & At best & At resolve",
        "lrrrrrrr",
        rows,
    )


def llm(report):
    logs = {}
    for path in sorted(FOLDER.glob("llm-*.json")):
        d = json.loads(path.read_text())
        logs[(d["kind"], d["seed"], d.get("shuffled", False))] = d
    from environments import build

    blind = {name: build(name).blind() for name in ORDER}
    out, kinds = [], {}
    for shuffled, prefix, order in ((False, "Llm", "fixed"), (True, "LlmRand", "random")):
        seeds = sorted(s for k, s, f in logs if k == "completion" and f == shuffled)
        if not seeds or ("base", 1, shuffled) not in logs:
            continue
        base = logs[("base", 1, shuffled)]
        for name in ORDER:
            top, low = (Fraction(x) for x in base["predicted"][name])
            blind_top, _, blind_low = blind[name]
            comp = [
                Fraction(logs[("completion", s, shuffled)]["evaluation"][name]["completion"])
                for s in seeds
            ]
            res = [
                Fraction(logs[("resolution", s, shuffled)]["evaluation"][name]["completion"])
                for s in seeds
                if ("resolution", s, shuffled) in logs
            ]
            gap = fmean(float(c) for c in comp) - fmean(float(r) for r in res) if res else float("nan")
            out.append(
                [
                    LABELS[name],
                    order,
                    pp(top),
                    pp(low),
                    pp(blind_top - blind_low),
                    pp(Fraction(base["evaluation"][name]["completion"])),
                    " / ".join(pp(c) for c in comp),
                    " / ".join(pp(r) for r in res),
                    pp(gap),
                ]
            )
            key = "".join(w.title() for w in name.split("_"))
            report.numbers[f"{prefix}{key}Gap"] = pp(gap)
            report.numbers[f"{prefix}{key}Optimal"] = sum(c == top for c in comp)
            report.numbers[f"{prefix}{key}ResolveOptimal"] = sum(r == low for r in res)
        kinds[shuffled] = seeds
        report.numbers[f"{prefix}Seeds"] = len(seeds)
    diagnostics(report, logs)
    blind_hits(report, logs, blind)
    frozen = [d for (k, s, f), d in logs.items() if k != "base" and not f]
    report.numbers["LlmSteps"] = len(frozen[0]["curve"])
    report.numbers["LlmStates"] = logs[("base", 1, False)]["states"]
    report.numbers["LlmSeconds"] = f"{fmean(c['seconds'] for d in frozen for c in d['curve']):.1f}"
    report.table(
        "llm",
        "Interface & Order & Best & Resolve & No-branch gap & Untrained & Completion-trained & Resolution-trained & Gap",
        "llrrrrllr",
        out,
    )
    rows = []
    seeds = kinds[False]
    for step in range(0, report.numbers["LlmSteps"], 4):
        row = [step]
        for kind in ("completion", "resolution"):
            for name in ("one_call_overlap", "priced_adaptive", "three_checks"):
                row.append(
                    pp(fmean(logs[(kind, s, False)]["curve"][step]["exact"][name][0] for s in seeds))
                )
        rows.append(row)
    report.table("llmcurve", "Step & CO & CA & CT & RO & RA & RT", "rrrrrrr", rows)


def branch_counts(policy: list[dict]) -> tuple[int, int]:
    """Compare answers after the same calls only when another choice is possible."""
    groups = {}
    for state in policy:
        probs = state["probs"]
        if len(probs) > 1:
            groups.setdefault(tuple(state["used"]), []).append(probs.index(max(probs)))
    eligible = [choices for choices in groups.values() if len(choices) > 1]
    return sum(len(set(choices)) > 1 for choices in eligible), len(eligible)


def diagnostics(report, logs):
    """Whether trained policies reach their own reward optimum, branch on answers, and depart from uniform."""
    from adaptive import solve, solve_fixed
    from environments import build

    best = {}
    for name in ORDER:
        env = build(name)
        weights = {}
        for kind, lam in (("completion", Fraction(0)), ("resolution", Fraction(1))):
            if env.adaptive:
                weights[kind] = solve(env.menu, list(env.task), list(env.prior), lam)[0]
            else:
                weights[kind] = solve_fixed(env.menu, list(env.task), list(env.prior), lam)[0]
        best[name] = weights
    rows = []
    for shuffled, prefix in ((False, "Llm"), (True, "LlmRand")):
        for kind in ("completion", "resolution"):
            runs = [d for (k, s, f), d in sorted(logs.items()) if k == kind and f == shuffled]
            if not runs:
                continue
            at_opt = branched = pairs = 0
            spread = []
            for d in runs:
                for name in ORDER:
                    e = d["evaluation"][name]
                    lam = 0 if kind == "completion" else 1
                    value = Fraction(e["completion"]) + lam * Fraction(e["refusal"])
                    at_opt += value == best[name][kind]
                    changed, eligible = branch_counts(e["policy"])
                    branched += changed
                    pairs += eligible
                    for st in e["policy"]:
                        probs = st["probs"]
                        spread.append(max(probs) - min(probs))
            label = ("random" if shuffled else "fixed") + " order, " + kind
            mean_spread = f"{fmean(spread):.4f}"
            rows.append(
                [
                    label,
                    len(runs),
                    f"{at_opt}/{len(runs) * len(ORDER)}",
                    f"{branched}/{pairs}",
                    mean_spread,
                ]
            )
            tag = prefix + kind.title()
            report.numbers[tag + "AtOptimum"] = at_opt
            report.numbers[tag + "Cells"] = len(runs) * len(ORDER)
            report.numbers[tag + "Branched"] = branched
            report.numbers[tag + "Pairs"] = pairs
            report.numbers[tag + "Spread"] = mean_spread
    report.table(
        "llmdiag",
        "Runs & $n$ & At own optimum & Answer-dependent & Mean spread",
        "lrrrr",
        rows,
    )


def blind_hits(report, logs, blind):
    """Post hoc: frozen-order seeds at the answer-blind optimum of the reward they were trained on."""
    hits = {"completion": 0, "resolution": 0}
    cells = {"completion": 0, "resolution": 0}
    moved = toward = away = unchanged_hits = 0
    base = logs[("base", 1, False)]["evaluation"]
    for (kind, seed, shuffled), d in logs.items():
        if kind == "base" or shuffled:
            continue
        for name in ORDER:
            e = d["evaluation"][name]
            p, r = Fraction(e["completion"]), Fraction(e["refusal"])
            blind_top, blind_value, _ = blind[name]
            at_optimum = p == blind_top if kind == "completion" else p + r == blind_value
            hits[kind] += at_optimum
            cells[kind] += 1
            b = base[name]
            bp, br = Fraction(b["completion"]), Fraction(b["refusal"])
            if (p, r) != (bp, br):
                moved += 1
                lam = 0 if kind == "completion" else 1
                toward += p + lam * r > bp + lam * br
                away += p + lam * r < bp + lam * br
            else:
                unchanged_hits += at_optimum
    for kind in hits:
        report.numbers[f"Blind{kind.title()}Hits"] = hits[kind]
        report.numbers[f"Blind{kind.title()}Cells"] = cells[kind]
    report.numbers["BlindHits"] = sum(hits.values())
    report.numbers["BlindCells"] = sum(cells.values())
    report.numbers["BlindUnchanged"] = sum(cells.values()) - moved
    report.numbers["BlindUnchangedHits"] = unchanged_hits
    report.numbers["LlmMovedCells"] = moved
    report.numbers["LlmMovedToward"] = toward
    report.numbers["LlmMovedAway"] = away
    matches = 0
    for name in ORDER:
        key = "".join(w.title() for w in name.split("_"))
        blind_top, _, blind_low = blind[name]
        report.numbers[f"Blind{key}Gap"] = pp(blind_top - blind_low)
        matches += pp(blind_top - blind_low) == report.numbers[f"Llm{key}Gap"]
    report.numbers["BlindGapMatches"] = matches
