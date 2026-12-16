"""Tables and numbers for the adaptive census, tabular agents and language-model fine-tuning."""

import json
from collections import Counter
from fractions import Fraction
from math import fsum
from statistics import fmean

from agent_tasks import policy_rates, states
from adaptive import Menu, maximal_sets
from environments import Environment, build
from frontier import RAW, records, require
from prefix import independent_example, shared_prefix, witness_gap
import multi_action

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


def prefix_census(report, rows: list[dict]) -> list[dict]:
    """Apply the two-set theorem separately from the locally frozen census."""
    classified, details = [], []
    weights = (Fraction(1, 4), Fraction(1), Fraction(4))
    for index, row in enumerate(rows):
        menu = Menu(tuple(map(tuple, row["queries"])), row["budget"], 5)
        maxima = maximal_sets(menu)
        if len(maxima) != 2:
            classified.append(row)
            continue
        a, b = maxima
        prefix = shared_prefix(menu)
        aligned = prefix is not None
        status = "aligned" if aligned else "conflict"
        require(row["status"] in ("open", status), f"Prefix disagreement at {index}")
        if aligned:
            require(row["search_max_loss"] < 1e-9, f"Unexpected prefix loss at {index}")
        gaps = [str(witness_gap(menu, w, aligned)) for w in weights] if a & b else ["NA"] * 3
        calls = "none" if prefix is None else " ".join(map(str, prefix)) or "empty"
        details.append([index, row["family"], a, b, a & b, calls, row["status"], status, *gaps])
        if row["status"] == "open":
            if not aligned:
                report.numbers.update(independent_example(menu))
            row = {**row, "status": status, "reason": "prefix" if aligned else "parity"}
        classified.append(row)
    report.numbers.update(
        PrefixMenus=len(details),
        PrefixOverlap=sum(bool(d[4]) for d in details),
        PrefixChecks=len(weights) * sum(bool(d[4]) for d in details),
    )
    report.table(
        "prefix",
        "Index & Family & A & B & Shared & Prefix & Frozen & Final & Gap 1/4 & Gap 1 & Gap 4",
        "rlrrrlllrrr",
        details,
    )
    return classified


def census(report) -> list[dict]:
    rows = list(records(FOLDER / "census.jsonl"))
    classified = prefix_census(report, rows)
    multi_action.report(report, rows, classified)
    out = []
    for family in ("unit", "priced"):
        sub = [r for r in rows if r["family"] == family]
        count = Counter((r["status"], r["reason"]) for r in sub)
        loss = [
            Fraction(v) for r in sub if "construction_loss" in r for v in r["construction_loss"].values()
        ]
        opened = [r for r in sub if r["status"] == "open"]
        final = [r for r in classified if r["family"] == family]
        totals = Counter(r["status"] for r in final)
        added = Counter(r["reason"] for r in final)
        out.append(
            [
                family.title(),
                len(sub),
                count[("aligned", "separation")],
                count[("aligned", "hub")],
                added["prefix"],
                totals["aligned"],
                totals["conflict"],
                totals["open"],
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
                f"Census{tag}Prefix": added["prefix"],
                f"Census{tag}Parity": added["parity"],
                f"Census{tag}FinalAligned": totals["aligned"],
                f"Census{tag}FinalConflict": totals["conflict"],
                f"Census{tag}FinalOpen": totals["open"],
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
        "Menus & $n$ & Separate & Addable & Prefix & Aligned & Conflict & Open",
        "lrrrrrrr",
        out,
    )
    return classified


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


def matched_runs(entries) -> dict:
    logs = {}
    for d in entries:
        key = d["kind"], d["seed"], d.get("shuffled", False)
        require(key not in logs, f"Duplicate run: {key}")
        logs[key] = d
    expected = {
        (kind, seed, shuffled)
        for shuffled in (False, True)
        for kind in ("base", "completion", "resolution")
        for seed in ((1,) if kind == "base" else (1, 2, 3))
    }
    require(set(logs) == expected, f"Unmatched runs: {sorted(set(logs) ^ expected)}")
    return logs


def action_rates(env: Environment, policy: list[dict]) -> tuple[float, float]:
    """Use recorded action probabilities (already order-averaged in the follow-up)."""
    table = {}
    for row in policy:
        used, seen, yes = frozenset(row["used"]), row["seen"], row["yes"]
        key = env.name, used, seen, yes
        probs = row["probs"]
        require(key not in table and len(probs) == len(env.actions(used, seen)), f"Bad state: {key}")
        require(all(0 <= p <= 1 for p in probs), f"Invalid action probabilities at {key}")
        mass = fsum(probs)
        require(abs(mass - 1) < 1e-6, f"Incorrect action mass at {key}")
        table[key] = [p / mass for p in probs]
    require(set(table) == {(env.name, *s) for s in states(env)}, f"Missing states: {env.name}")
    return policy_rates(env, table)


def policy_contrasts(logs, env: Environment, seeds: list[int], shuffled: bool) -> list:
    contrasts = []
    for seed in seeds:
        rates = []
        for kind in ("completion", "resolution"):
            log = logs[kind, seed, shuffled]
            entry = log["evaluation"][env.name]
            p, r = action_rates(env, entry["policy"])
            archived = log["final_stochastic"][env.name]
            require(
                all(abs(x - y) <= 2e-6 for x, y in zip((p, r), archived, strict=True)),
                f"Archived rates differ: {env.name}, {kind}, seed {seed}, shuffled={shuffled}",
            )
            rates.append((Fraction(entry["completion"]), p, r))
        (a, p, r), (b, q, s) = rates
        contrasts.append((seed, a - b, p - q, p, r, q, s))
    return contrasts


def policy_rows(report, logs, seeds, blind):
    def rate(value):
        return f"{100 * float(value):.2f}".rstrip("0").rstrip(".")

    out, paired = [], []
    for shuffled, prefix, order in ((False, "Llm", "fixed"), (True, "LlmRand", "random")):
        base = logs[("base", 1, shuffled)]
        for name in ORDER:
            top, low = (Fraction(x) for x in base["predicted"][name])
            blind_top, _, blind_low = blind[name]
            comp, res = (
                [Fraction(logs[kind, s, shuffled]["evaluation"][name]["completion"]) for s in seeds]
                for kind in ("completion", "resolution")
            )
            contrasts = policy_contrasts(logs, build(name), seeds, shuffled)
            greedy_points = float(100 * sum(row[1] for row in contrasts) / len(contrasts))
            sampled = fmean(row[2] for row in contrasts)
            for seed, *values in contrasts:
                paired.append([name, order, seed, *(f"{100 * float(x):.8f}" for x in values)])
            out.append(
                [
                    LABELS[name],
                    order,
                    rate(top),
                    rate(low),
                    rate(blind_top - blind_low),
                    rate(Fraction(base["evaluation"][name]["completion"])),
                    " / ".join(rate(c) for c in comp),
                    " / ".join(rate(r) for r in res),
                    f"{greedy_points:.2f}",
                    f"{100 * sampled:.4f}",
                ]
            )
            key = "".join(w.title() for w in name.split("_"))
            report.numbers[f"{prefix}{key}Gap"] = f"{greedy_points:.1f}"
            report.numbers[f"{prefix}{key}GreedyGap"] = f"{greedy_points:.2f}"
            report.numbers[f"{prefix}{key}SampledGap"] = f"{100 * sampled:.4f}"
            report.numbers[f"{prefix}{key}Optimal"] = sum(c == top for c in comp)
            report.numbers[f"{prefix}{key}ResolveOptimal"] = sum(r == low for r in res)
        report.numbers[f"{prefix}Seeds"] = len(seeds)
    return out, paired


def first_choices(policy: list[dict]) -> tuple[int, int]:
    choices = [s["probs"] for s in policy if len(s["probs"]) > 1]
    return sum(p.index(max(p)) == 0 for p in choices), len(choices)


def position_control(report, logs, seeds) -> None:
    """Post hoc fixed-order control, including off-path states with a real choice."""
    positions, gaps = [], []
    for name in ORDER:
        env = build(name)
        first = env.evaluate(lambda env, used, seen, yes, options: options[0])
        best, least = env.predicted()
        rates = {}
        for kind in ("completion", "resolution"):
            runs = [logs[kind, seed, False]["evaluation"][name] for seed in seeds]
            outcomes = [(Fraction(e["completion"]), Fraction(e["refusal"])) for e in runs]
            counts = [first_choices(e["policy"]) for e in runs]
            rates[kind] = sum(p for p, _ in outcomes) / len(seeds)
            positions.append(
                [
                    name,
                    kind,
                    str(first[0]),
                    str(first[1]),
                    sum(a for a, _ in counts),
                    sum(b for _, b in counts),
                    outcomes.count(first),
                    len(seeds),
                ]
            )
        c, r = rates["completion"], rates["resolution"]
        parts = (best - least, c - best, least - r, c - r)
        require(sum(parts[:3]) == parts[3], "Gap decomposition mismatch")
        gaps.append([LABELS[name], *(f"{float(100 * v):.2f}" for v in parts)])
    for kind in ("completion", "resolution"):
        totals = [sum(row[i] for row in positions if row[1] == kind) for i in range(4, 8)]
        for suffix, value in zip(("Hits", "Choices", "Matches", "Cells"), totals, strict=True):
            report.numbers["First" + kind.title() + suffix] = value
    report.table(
        "position",
        "Interface & Reward & First P & First R & First choices & Choices & Matches & Cells",
        "llrrrrrr",
        positions,
    )
    report.table(
        "decomposition",
        "Interface & Optimal & Completion term & Resolution term & Observed",
        "lrrrr",
        gaps,
    )


def llm(report):
    logs = matched_runs(json.loads(path.read_text()) for path in sorted(FOLDER.glob("llm-*.json")))
    blind = {name: build(name).blind() for name in ORDER}
    seeds = sorted(s for k, s, f in logs if k == "completion" and not f)
    out, paired = policy_rows(report, logs, seeds, blind)
    position_control(report, logs, seeds)
    diagnostics(report, logs)
    blind_hits(report, logs, blind)
    base = logs["base", 1, False]["evaluation"]["one_call_overlap"]
    trained = [logs["resolution", s, False]["evaluation"]["one_call_overlap"] for s in seeds]
    scores = [Fraction(e["completion"]) + Fraction(e["refusal"]) for e in [base, *trained]]
    require(len(set(scores[1:])) == 1, "Overlap resolution rewards differ by seed")
    report.numbers.update(
        OverlapBaseReward=pp(scores[0]),
        OverlapTrainedReward=pp(scores[1]),
        OverlapRewardLoss=pp(scores[0] - scores[1]),
    )
    frozen = [d for (k, s, f), d in logs.items() if k != "base" and not f]
    report.numbers["LlmSteps"] = len(frozen[0]["curve"])
    report.numbers["LlmStates"] = logs[("base", 1, False)]["states"]
    report.numbers["LlmSeconds"] = f"{fmean(c['seconds'] for d in frozen for c in d['curve']):.1f}"
    report.table(
        "llm",
        "Interface & Order & Best & Resolve & Blind gap & Base & Completion-trained & Resolution-trained & Greedy & Sampled",
        "llrrrrllrr",
        out,
    )
    report.table(
        "policygap",
        "Interface & Order & Seed & Greedy gap & Sampled gap & P complete & R complete & P resolve & R resolve",
        "llrrrrrrr",
        paired,
    )
    rows = []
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
    transitions = Counter()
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
            before = bp == blind_top if kind == "completion" else bp + br == blind_value
            transitions[before, at_optimum] += 1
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
    report.numbers.update(
        BlindBoth=transitions[True, True],
        BlindGained=transitions[False, True],
        BlindLost=transitions[True, False],
        BlindNeither=transitions[False, False],
        BlindBaseHits=transitions[True, True] + transitions[True, False],
        BlindChange=pp((transitions[False, True] - transitions[True, False]) / sum(cells.values())),
    )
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
