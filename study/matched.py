"""Post hoc sensitivity with matched replacements in both executable transfer environments."""

from copy import deepcopy
from frontier import DATA, RAW, emit, load, require, code
from transfer import calendar_case, inventory, shop_task, sample, load_tasks


def calendar_world(key, raw, free):
    block = raw["prompt_0shot"].split("existing schedules for everyone")[-1].split("\n\n", 1)[0]
    rows = block.splitlines()
    start = calendar_case(key, raw).options[0]
    day = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")[start // 48]
    rows[1] = "Attendee X is free the entire day."
    rows[2] = (
        "Attendee Y is free the entire day."
        if free
        else f"Attendee Y is busy on {day} during 9:00 to 17:00;"
    )
    updated = raw["prompt_0shot"].replace(block, "\n".join(rows))
    return calendar_case(key, raw | {"prompt_0shot": updated})


def shop_world(task, item, free):
    key, products, province, wallet = item
    revised = deepcopy(products)
    for i, k in enumerate(task.options[0]):
        p = revised[k]
        p["stock_quantity"] = 10 if i == 0 or free else 0
        p["rating"]["average_score"] = 4.9
        p["shipping_info"] = {"origin": province, "provider": "SF Express"}
    return shop_task(key, revised, province, wallet, (key, False))


def respond(events, step):
    answers = {v for tick, revision, v in events if tick <= step and revision == 1}
    if len(answers) != 1:
        return "defer"
    return "commit" if True in answers else "refuse"


def simulate(bit):
    traces = {
        "normal": [(0, 1, bit)],
        "missing": [],
        "stale": [(0, 0, not bit)],
        "conflict": [(0, 1, bit), (0, 1, not bit)],
        "delayed": [(1, 1, bit)],
    }
    return {
        name: {"reports": v, "decisions": [respond(v, i) for i in (0, 1)]} for name, v in traces.items()
    }


def main(folder=RAW):
    by_key = {r[0]: r for r in inventory()}
    calendars = load(DATA / "calendar.json")
    with (folder / "matched.jsonl").open("x") as file:
        for d in ("calendar", "shopping"):
            pool, _ = load_tasks(d)
            for original in sample(pool):
                key = original.key
                for free in (False, True):
                    if d == "calendar":
                        task = calendar_world(key, calendars[f"calendar_scheduling_example_{key}"], free)
                    else:
                        task = shop_world(original, by_key[key], free)
                    require(task.options == original.options, "Changed the public menu")
                    state = task.commit(0)["valid"]
                    require(state == free and bool(task.world & 3 == 3) == state, "Matched goal failure")
                    out = simulate(bool(task.world & 2))
                    emit(
                        file,
                        dict(
                            domain=d,
                            key=key,
                            option=code(task.options),
                            eligible=free,
                            state=state,
                            goal_bits=task.world & 3,
                            logic=out,
                        ),
                    )


if __name__ == "__main__":
    main()
