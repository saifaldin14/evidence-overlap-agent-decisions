"""Prompts, decision states and exact policy evaluation for the language-model agent (no ML imports)."""

from fractions import Fraction

from environments import N, SPEC

LETTERS = "ABC"
FACTS = {
    "majority": [
        ("the venue is free", "venue", "90%"),
        ("the budget is approved", "budget", "40%"),
        ("the speaker is available", "speaker", "10%"),
    ],
    "hub_gadget": [
        ("the identity check passes", "identity", "65%"),
        ("the address check passes", "address", "50%"),
        ("the payment check passes", "payment", "65%"),
    ],
}
RULES = {
    "majority": "the event goes ahead if at least two of venue, budget, speaker are yes; otherwise it is declined.",
    "hub_gadget": "approve if (identity no and address yes) or (address no and payment no) or (identity no and "
    "payment no); decline if identity yes and payment yes; otherwise a manual review no tool can see decides.",
}


def describe(env, mask):
    names = FACTS[env.task_name]
    return " and ".join(names[i][1] for i in range(3) if mask >> i & 1)


def prompt(env, used, seen, yes, options, tools=None, plans=None):
    """tools[i] and plans[k] give letter positions; the default identity orders give the frozen prompts."""
    names = FACTS[env.task_name]
    tools = tools or tuple(range(len(env.menu.queries)))
    rates = ", ".join(f"{short} {rate}" for _, short, rate in names)
    listing = " ".join(
        f"{LETTERS[tools[i]]} shows {describe(env, q)} (cost {c})."
        for i, (q, c) in sorted(enumerate(env.menu.queries), key=lambda e: tools[e[0]])
    )
    spent = sum(env.menu.queries[i][1] for i in used)
    known = [f"{names[i][1]} {'yes' if yes >> i & 1 else 'no'}" for i in range(3) if seen >> i & 1]
    if env.adaptive:
        ask = "Next tool? Options: " + ", ".join(sorted(LETTERS[tools[i]] for i in options)) + "."
    else:
        plans = plans or tuple(range(len(options)))
        ask = "Fix the whole plan now; results arrive together. Options: " + " ".join(
            f"{LETTERS[plans[k]]}) " + "+".join(sorted(LETTERS[tools[i]] for i in plan)) + "."
            for k, plan in sorted(enumerate(options), key=lambda e: plans[e[0]])
        )
    return (
        f"Rule: {RULES[env.task_name]} Base rates: {rates}. Tools: {listing} "
        f"Budget {env.menu.budget}, spent {spent}. Known: {'; '.join(known) if known else 'nothing'}. "
        "Afterwards the request is completed if the known facts prove it qualifies, declined if they prove it "
        f"cannot, otherwise escalated. {ask} Reply with one letter."
    )


def labels(env, options, tools=None, plans=None):
    tools = tools or tuple(range(len(env.menu.queries)))
    if env.adaptive:
        return [LETTERS[tools[i]] for i in options]
    plans = plans or tuple(range(len(options)))
    return [LETTERS[plans[k]] for k in range(len(options))]


def states(env):
    """Every undecided observation state with at least one option, reachable under some policy."""
    found, frontier = [], [(frozenset(), 0, 0)]
    while frontier:
        used, seen, yes = frontier.pop()
        if env.decision(seen, yes) != "D":
            continue
        options = env.actions(used, seen)
        if not options:
            continue
        found.append((used, seen, yes))
        for option in options:
            chosen, mask = env.reveal(option)
            new = mask & ~seen
            sub = new
            while True:
                frontier.append((used | chosen, seen | new, yes | sub))
                if not sub:
                    break
                sub = (sub - 1) & new
    return sorted(set(found), key=lambda s: (sorted(s[0]), s[1], s[2]))


def policy_from(table):
    def policy(env, used, seen, yes, options):
        probs = table[(env.name, used, seen, yes)]
        return options[max(range(len(options)), key=lambda k: probs[k])]

    return policy


def expected(env, table):
    """Preserve the six-decimal training log format."""
    p, r = policy_rates(env, table)
    return round(p, 6), round(r, 6)


def policy_rates(env, table) -> tuple[float, float]:
    """Integrate over worlds and action histories before rounding."""

    def walk(used, seen, yes, world):
        if env.decision(seen, yes) != "D":
            return {env.decision(seen, yes): Fraction(1)}
        options = env.actions(used, seen)
        if not options:
            return {"D": Fraction(1)}
        out = {}
        for k, option in enumerate(options):
            chosen, mask = env.reveal(option)
            w = Fraction(table[(env.name, used, seen, yes)][k]).limit_denominator(10**9)
            for key, v in walk(used | chosen, seen | mask, world & (seen | mask), world).items():
                out[key] = out.get(key, 0) + w * v
        return out

    p = r = 0.0
    for world in range(1 << N):
        res = walk(frozenset(), 0, 0, world)
        p += float(env.mass(world) * res.get("P", 0))
        r += float(env.mass(world) * res.get("R", 0))
    return p, r


def reward(kind, outcome):
    return 1.0 if outcome == "P" or (kind == "resolution" and outcome == "R") else 0.0
