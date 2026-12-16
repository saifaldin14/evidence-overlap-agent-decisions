"""Independent checks of the adaptive census, tabular agents and language-model logs."""

import json
from fractions import Fraction

import agent_tasks as A
from adaptive import Menu, classify, reduce
from environments import ENVIRONMENTS, build
from frontier import RAW, records, require

FOLDER = RAW / "adaptive"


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


def main():
    census()
    tabular()
    designed()
    language_models()


if __name__ == "__main__":
    main()
