"""Development scoring diagnostics and reanalysis of the released pilot projection."""

import itertools
import json
import tarfile
from collections import Counter
from frontier import DATA, RAW, records


def reference():
    from development import shop, calendar

    results = []
    for i in (0, 600, 700, 800, 900):
        options, check = calendar(i)
        results.append({"domain": "calendar", "case": i, "matching_first": True, "slots": len(options)})
    for level in (1, 2, 3):
        with (
            shop(level) as (alternative, items, submit, count),
            tarfile.open(DATA / f"shop{level}.gz") as arc,
        ):
            info = json.load(arc.extractfile(f"database_level{level}/case_1/validation_cases.json"))
            gold = tuple(p["product_id"] for p in info["ground_truth_products"])
            extra = next(k for k in items if k not in gold and items[k]["stock_quantity"] > 0)
            results.append(
                dict(
                    domain="shopping",
                    level=level,
                    case=1,
                    choices=count,
                    gold=submit(gold),
                    extra=submit(gold + (extra,)),
                    alternative=submit(alternative),
                    missing=submit(gold[:-1]),
                )
            )
    return results


def pilot_counts(folder=RAW):
    counts = Counter()
    wins = set()
    for r in records(folder / "pilot.jsonl"):

        def valid(x):
            if r["op"].startswith("return_"):
                return x["status"] and x["items"] and (x["original"] or x["gift"])
            return all(x.values())

        def possible(hidden):
            return {
                valid(r["facts"] | dict(zip(hidden, a)))
                for a in itertools.product((True, False), repeat=len(hidden))
            }

        if len(possible(r["hidden"])) < 2:
            continue
        d = r["domain"].capitalize()
        counts[d + "Pairs"] += 1
        counts[d + "Ceiling"] += any(possible([key]) == {True} for key in r["hidden"])
        for k in ("fixed", "targeted"):
            counts[d + k.capitalize()] += r[k] == "P"
        if r["targeted"] == "R" and not valid(r["facts"]) and r["fixed"] == "E":
            counts["Wins"] += 1
            wins.add(r["id"])
            counts["ErrorWins"] += r["error"]
            counts["ChangedWins"] += r["changed"]
    return dict(counts, Distinct=len(wins))


if __name__ == "__main__":
    print(pilot_counts())
