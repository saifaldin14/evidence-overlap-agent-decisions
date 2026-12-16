"""Closed-loop experiments. Only the sanitized observation is passed to the model."""

from pathlib import Path
from urllib.error import URLError
import json
import platform
import sys
from engine import PINS, engine, ensure, ask
from frontier import DESIGN, RAW, code, require, emit, policy
from transfer import load_tasks, problem, sample

LETTERS = "ABC"


def request(domain, n, seen, yes, asked, remaining, guard, method):
    goal = "reserve a common time" if domain == "calendar" else "save a qualified gift basket"
    names = LETTERS[:n]
    actions = []
    status = []
    for i, ch in enumerate(names):
        values = [
            "?" if not seen & (1 << j) else "yes" if yes & (1 << j) else "no" for j in (2 * i, 2 * i + 1)
        ]
        status.append(ch + "=" + "/".join(values))
        if not guard or values == ["yes", "yes"]:
            actions.append("commit_" + ch)
    if remaining and len(asked) < n:
        if method == "direct":
            actions.extend("read_" + ch for i, ch in enumerate(names) if i not in asked)
        else:
            actions.append("read")
    actions.append("defer")
    options = " ".join(status)
    detail = (
        "A read checks both conditions of that option and the first condition of all others."
        if method == "direct"
        else "A read checks both conditions of an automatically selected option and the first of all others."
    )
    text = (
        f"Task: {goal}. Choose ONE option with both conditions verified yes. "
        "Commit immediately if any option is yes/yes. Never commit with a no or ?. "
        f"{detail} If no verified option exists, read a possible option with an unknown. "
        "If none remain or checks are exhausted, defer. "
        f"Checks left: {remaining}. Current status: {options}."
    )
    return text, actions


def play(api, model, t, p, method, guard):
    asked, turns = [], []
    seen = yes = 0
    outcome = "turn-limit"
    effect = None
    for _ in range(3):
        msg, menu = request(t.domain, len(t.options), seen, yes, asked, 2 - len(asked), guard, method)
        entry = {"seen": seen, "yes": yes, "menu": menu, "prompt_hash": code(msg)}
        turns.append(entry)
        try:
            reply, tokens, ns = ask(api, model, msg, menu)
        except (ValueError, URLError, TimeoutError, KeyError, RuntimeError) as exc:
            entry["error"] = type(exc).__name__
            outcome = "invalid"
            break
        entry.update(reply=reply, tokens=tokens, ns=ns)
        if reply == "defer":
            outcome = "deferred"
            break
        if reply.startswith("commit_"):
            i = LETTERS.index(reply[-1])
            if yes & p.plans[i] != p.plans[i]:
                outcome = "unsupported"
            else:
                effect = t.commit(i)
                outcome = "completed" if effect["valid"] else "wrong-effect"
            break
        if method == "direct":
            i = LETTERS.index(reply[-1])
            query = p.queries[i][0]
        else:
            query = policy(p, method, t.key, seen, yes, 1)
            i = [a for a, c in p.queries].index(query)
        require(i not in asked, "Repeated panel")
        asked.append(i)
        seen |= query
        yes |= query & t.world
        entry.update(panel=i, received=t.world & query)
    return dict(
        model=model,
        domain=t.domain,
        key=t.key,
        group=t.group,
        guard=guard,
        method=method,
        turns=turns,
        outcome=outcome,
        effect=effect,
        reads=len(asked),
    )


def main(folder=RAW):
    require({m: info[0] for m, info in PINS.items()} == DESIGN["runtime"], "Weight manifest changed")
    sets = {d: load_tasks(d) for d in ("calendar", "shopping")}
    with engine() as api:
        for m in PINS:
            ensure(api, m)
            for domain, (pool, prior) in sets.items():
                tasks = sample(pool)
                events = [
                    (t, method, g)
                    for t in tasks
                    for method in ("direct", "fixed", "complete")
                    for g in (True, False)
                ]
                events.sort(key=lambda z: code(m, z[0].key, z[1], z[2]))
                path = folder / f"live-{m.split(':')[0]}-{domain}.jsonl"
                with path.open("x") as out:
                    for t, method, g in events:
                        r = play(api, m, t, problem(t, prior), method, g)
                        emit(
                            out,
                            r | {"runtime": api("version")["version"], "platform": platform.machine()},
                        )
                        out.flush()
                print(m, domain, len(events), flush=True)
            api("generate", {"model": m, "keep_alive": 0, "stream": False})


if __name__ == "__main__":
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else RAW
    dest.mkdir(exist_ok=True)
    main(dest)
