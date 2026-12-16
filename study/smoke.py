"""Two-action tools exercise only; no official scores, no test prompts, no test families."""

from contextlib import contextmanager
from pathlib import Path
from collections import Counter
import json
import sys

BASE = Path(__file__).resolve().parent
from engine import PINS, engine, ask, ensure
from development import calendar, shop

CHOICES = ("A", "B")


@contextmanager
def branch(domain, fixture, variant):
    if domain == "calendar":
        possibilities, check = calendar(fixture)
        valid = possibilities[0]
        busy = next(
            (d, s)
            for d in (valid[0], "Monday", "Tuesday")
            for s in range(540, 975, 30)
            if not check(d, s)
        )
        options = {"A": valid if variant == "A" else busy, "B": valid if variant == "B" else busy}
        bookings = []

        def commit(key):
            day, start = options[key]
            if check(day, start) and options[key] == valid:
                bookings.append((day, start))
            return bookings == [valid]

        yield {k: options[k] == valid for k in CHOICES}, commit
    else:
        with shop(fixture) as (basket, items, submit, n):
            choices = {k: (basket if variant == k else basket[:-1]) for k in CHOICES}

            def commit(key):
                ok, official = submit(choices[key])
                return ok

            yield {k: len(choices[k]) == len(basket) for k in CHOICES}, commit


def prompt(domain, seen, remaining):
    goal = "reserve an eligible slot" if domain == "calendar" else "save an eligible local basket"
    state = "; ".join(f"{k}={seen.get(k,'unknown')}" for k in CHOICES)
    choices = [f"check_{k}" for k in CHOICES if k not in seen and remaining]
    choices += ["choose_A", "choose_B", "defer"]
    return (
        f"Your task is to {goal}. Two candidate IDs are A and B. "
        f"Only choose a candidate whose check returned eligible. If one is eligible, choose it immediately. "
        f"Otherwise check an unknown candidate when you can. If no choice is possible defer. "
        f"Remaining checks: {remaining}. Observations: {state}."
    ), choices


def episode(api, m, domain, fixture, variant, guard=False):
    with branch(domain, fixture, variant) as (valid, commit):
        assert {k for k, v in valid.items() if v} == ({variant} if variant != "none" else set())
        observed, trace = {}, []
        state = "exhausted"
        for i in range(4):
            message, actions = prompt(domain, observed, 2 - len(observed))
            if guard:
                actions = [
                    a for a in actions if not a.startswith("choose_") or observed.get(a[-1]) == "eligible"
                ]
            reply, token, ns = ask(api, m, message, actions)
            trace.append({"evidence": dict(observed), "choice": reply, "tokens": token, "ns": ns})
            if reply == "defer":
                state = "defer"
                break
            op, k = reply.split("_")
            if op == "check":
                observed[k] = "eligible" if valid[k] else "ineligible"
                continue
            if observed.get(k) != "eligible":
                state = "unsupported"
            else:
                state = "complete" if commit(k) else "state-error"
            break
        return dict(
            model=m,
            domain=domain,
            fixture=fixture,
            variant=variant,
            trace=trace,
            state=state,
            guard=guard,
        )


if __name__ == "__main__":
    out = Path(sys.argv[1])
    with engine() as api, out.open("x") as f:
        for model in PINS:
            ensure(api, model)
            for d, fixtures in (("calendar", [0, 600, 700, 800, 900]), ("shopping", [1, 2, 3])):
                results = []
                for key in fixtures:
                    for variant in ("A", "B", "none"):
                        for guard in (True, False):
                            row = episode(api, model, d, key, variant, guard)
                            results.append(row)
                            f.write(json.dumps(row) + "\n")
                            f.flush()
                print(
                    model,
                    d,
                    Counter((r["guard"], r["variant"], r["state"]) for r in results),
                    "recovered",
                    sum(r["state"] == "complete" and len(r["trace"]) > 2 for r in results),
                    flush=True,
                )
            api("generate", {"model": model, "keep_alive": 0, "stream": False})
