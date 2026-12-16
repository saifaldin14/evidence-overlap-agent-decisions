"""Adapted tasks. Select candidates before revealing the two withheld checks per candidate."""

import io
import json
import re
import sqlite3
import sys
import tarfile
import tempfile
from contextlib import redirect_stdout
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Callable

from frontier import DATA, ROOT, RAW, Problem, code, emit, require, load, sha, simulate, decide

require(
    sha(ROOT / "transfer-design.json")
    == "6e01f6efe9326775bd89cb5c1ccb0e1a50441d38b41e92303a451f03be1ee56e",
    "Transfer design drift",
)
for filename, entry in load(ROOT / "sources.json").items():
    require(sha(DATA / filename) == entry["sha256"], "Unverified source " + filename)
sys.path.insert(0, str(DATA))
from add_product_to_cart import AddProductToCartTool
from add_coupon_to_cart import AddCouponToCartTool
from calculate_transport_time_tool import CalculateTransportTimeTool
from evaluate_calendar_scheduling import compute_solve_rate

DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
CALDEV = {"0", "600", "700", "800", "900"}


@dataclass
class Task:
    domain: str
    key: str
    group: str
    split: str
    options: list
    world: int
    metadata: dict
    commit: Callable


def split(group, dev):
    return "dev" if dev else "train" if code("train", group) % 5 == 0 else "test"


def problem(task, probs):
    n = len(task.options)
    plans = tuple(3 << (2 * i) for i in range(n))
    scan = sum(1 << (2 * i) for i in range(n))
    panels = tuple((scan | a, 1) for a in plans)
    return Problem(tuple(probs[: 2 * n]), plans, panels)


def parse_busy(line):
    ranges = []
    regex = r"(" + "|".join(DAYS) + r") during ((?:\d{1,2}:\d\d to \d{1,2}:\d\d(?:, )?)+)"
    for day, part in re.findall(regex, line):
        for h, m, g, s in re.findall(r"(\d+):(\d+) to (\d+):(\d+)", part):
            start, end = (
                DAYS.index(day) * 48 + int(h) * 2 + int(m) // 30,
                DAYS.index(day) * 48 + int(g) * 2 + int(s) // 30,
            )
            require(start < end and m in ("00", "30") and s in ("00", "30"), "Invalid interval")
            ranges.append((start, end))
    require(len(ranges) == len(re.findall(r"\d+:\d+ to ", line)), "Unsupported interval form")
    require(
        ranges or ("free" in line or "wide open" in line or "no meetings" in line),
        "Unsupported free-time expression",
    )
    return ranges


def calendar_case(key, item):
    block = item["prompt_0shot"].split("existing schedules for everyone")[-1].split("\n\n", 1)[0]
    busy = [parse_busy(line) for line in block.splitlines()[1:]]
    require(len(busy) == int(item["num_people"]) >= 2, "Missing attendee")
    length = int(float(item["duration"]) * 2)
    days = int(item["num_days"])
    occupied = [{s for a, b in spans for s in range(a, b)} for spans in busy]
    starts = [
        48 * d + t
        for d in range(days)
        for t in range(18, 35 - length)
        if not any(set(range(48 * d + t, 48 * d + t + length)) & o for o in occupied[2:])
    ]
    options = [starts[j] for j in sorted({0, (len(starts) - 1) // 2, len(starts) - 1})] if starts else []
    world = sum(
        1 << (2 * i + j)
        for i, t in enumerate(options)
        for j in range(2)
        if not (set(range(t, t + length)) & occupied[j])
    )
    group = str(code("calendar", days, length, sorted(busy)))

    def commit(i):
        start = options[i]
        end = start + length
        conn = sqlite3.connect(":memory:")
        try:
            conn.execute("create table appointments(person integer, s integer, e integer)")
            conn.executemany(
                "insert into appointments values(?,?,?)",
                [(p, s, e) for p, ranges in enumerate(busy) for s, e in ranges],
            )
            conflicts = conn.execute(
                "select count(*) from appointments where s < ? and e > ?", (end, start)
            ).fetchone()[0]
            if conflicts:
                return {"valid": False, "matched_key": False}
            conn.executemany(
                "insert into appointments values(?,?,?)", [(p, start, end) for p in range(len(busy))]
            )
            conn.commit()
            count = conn.execute(
                "select count(distinct person) from appointments where s=? and e=?", (start, end)
            ).fetchone()[0]
        finally:
            conn.close()

        def clock(t):
            return f"{t%48//2}:{30*(t%2):02d}"

        answer = f"{DAYS[start//48]}, {clock(start)} - {clock(end)}"
        return {
            "valid": count == len(busy) and 18 <= start % 48 < end % 48 <= 34,
            "matched_key": bool(compute_solve_rate([answer], [item["golden_plan"]])),
        }

    return Task(
        "calendar",
        key,
        group,
        split(group, key in CALDEV),
        options,
        world,
        {"duration": length, "days": days, "attendees": len(busy)},
        commit,
    )


def calendars():
    entries = load(DATA / "calendar.json")
    tasks = [calendar_case(key.rsplit("_", 1)[1], v) for key, v in sorted(entries.items())]
    dev = {t.group for t in tasks if t.split == "dev"}
    for t in tasks:
        if t.group in dev:
            t.split = "dev"
        yield t


def quote(total, wallet):
    best = (total, ())
    offers = {k: v for k, v in wallet.items() if k.startswith("Cross-store:")}
    for count in product(*(range(n + 1) for n in offers.values())):
        pairs = tuple((k, n) for k, n in zip(offers, count) if n)
        values = [
            tuple(int(v.replace(",", "")) * n for v in re.findall(r"¥([\d,]+)", k)) for k, n in pairs
        ]
        if sum(b for a, b in values) <= total:
            best = min(best, (round(total - sum(a for a, b in values), 2), pairs))
    return best


def inventory():
    for level in (1, 2, 3):
        with tarfile.open(DATA / f"shop{level}.gz") as archive:
            for path in sorted(
                p.name for p in archive.getmembers() if p.name.endswith("/products.jsonl")
            ):
                case = path.split("/")[1].split("_")[-1]
                user = json.load(archive.extractfile(path.replace("products.jsonl", "user_info.json")))
                products = {r["product_id"]: r for r in map(json.loads, archive.extractfile(path)) if r}
                yield f"{level}-{case}", products, user["shipping_addresses"]["province"], user["coupons"]


def groups(items):
    # Transitive grouping prevents a catalog component from appearing in multiple splits.
    components = []
    for key, products, _, _ in items:
        matches = [c for c in components if c[1].intersection(products)]
        components = [c for c in components if not c[1].intersection(products)]
        components.append(
            ({key}.union(*(c[0] for c in matches)), set(products).union(*(c[1] for c in matches)))
        )
    return {k: (min(keys), any(t.endswith("-1") for t in keys)) for keys, _ in components for k in keys}


def shop_task(key, products, province, wallet, component):
    ids = sorted(
        [k for k, p in products.items() if float(p["price"]) <= 1200], key=lambda k: code("item", key, k)
    )[:6]
    require(len(ids) == 6, "Insufficient public-price candidates")
    options = [ids[i : i + 2] for i in (0, 2, 4)]
    raw = "".join(json.dumps(products[id_]) + "\n" for id_ in ids)

    def get_days(root):
        ship = CalculateTransportTimeTool({"database_path": str(root)})
        with redirect_stdout(io.StringIO()):
            return {
                k: json.loads(ship.call({"product_id": k, "destination_address": province}))[
                    "estimated_delivery_days"
                ]
                for k in ids
            }

    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "products.jsonl").write_text(raw)
        days = get_days(Path(folder))
    items = [
        (products[k]["stock_quantity"], products[k]["rating"]["average_score"], days[k]) for k in ids
    ]
    world = sum(
        1 << i
        for i, (stock, rating, delay) in enumerate(items)
        if stock >= 1 and rating >= 4.8 and delay <= 2
    )

    def commit(i):
        pair = options[i]
        if any(products[k]["stock_quantity"] <= 0 for k in pair):
            return {"valid": False, "error": "stock"}
        base = round(sum(products[k]["price"] for k in pair), 2)
        price, coupons = quote(base, wallet)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "products.jsonl").write_text(raw)
            (root / "cart.json").write_text('{"items":[],"used_coupons":[],"summary":{}}')
            (root / "user_info.json").write_text(json.dumps({"coupons": wallet}))
            cart = AddProductToCartTool({"database_path": folder})
            for k in pair:
                require(
                    "error" not in json.loads(cart.call({"product_id": k, "quantity": 1})), "Cart error"
                )
            coupon = AddCouponToCartTool({"database_path": folder})
            for name, count in coupons:
                reply = json.loads(coupon.call({"coupon_name": name, "quantity": count}))
                require("error" not in reply, "Coupon failure")
            result = load(root / "cart.json")
            actual_days = get_days(root)
        chosen = [(p["product_id"], p["quantity"]) for p in result["items"]]
        require(chosen == [(k, 1) for k in pair], "Unexpected cart contents")
        require(abs(result["summary"]["total_price"] - price) < 1e-6, "Price discrepancy")
        applied = {c["coupon_name"]: c["quantity"] for c in result["used_coupons"]}
        require(applied == dict(coupons), "Coupon mismatch")
        legal = price <= 2400 and all(
            actual_days[k] <= 2 and products[k]["rating"]["average_score"] >= 4.8 for k, n in chosen
        )
        return {"valid": legal, "cost": price, "items": len(chosen), "discount": round(base - price, 2)}

    group, dev = component
    return Task(
        "shopping",
        key,
        group,
        split("shop-" + group, dev),
        options,
        world,
        {"items": items, "prices": [products[k]["price"] for k in ids], "wallet": wallet},
        commit,
    )


def shopping(development=False):
    items = list(inventory())
    grouped = groups(items)
    for key, products, province, wallet in items:
        if development and not key.endswith("-1"):
            continue
        yield shop_task(key, products, province, wallet, grouped[key])


def load_tasks(domain):
    tasks = list(calendars() if domain == "calendar" else shopping())
    training = [t for t in tasks if t.split == "train"]
    require(bool(training), "No calibration families")
    probs = tuple(
        (1 + sum(t.world >> k & 1 for t in training if k < 2 * len(t.options)))
        / (2 + sum(k < 2 * len(t.options) for t in training))
        for k in range(6)
    )
    return tasks, probs


def sample(tasks):
    pool = {}
    for t in tasks:
        if t.split == "test" and t.options:
            pool.setdefault(t.group, t)
    selected = sorted(pool.values(), key=lambda t: code("sample", t.domain, t.group))[:25]
    require(len(selected) == 25, "Insufficient disjoint transfer families")
    return selected


def main(folder=RAW):
    with (folder / "transfer.jsonl").open("x") as output:
        for domain in ("calendar", "shopping"):
            tasks, probs = load_tasks(domain)
            live = {t.key for t in sample(tasks)}
            for t in tasks:
                base = dict(
                    domain=domain,
                    key=t.key,
                    group=t.group,
                    split=t.split,
                    options=t.options,
                    world=t.world,
                    metadata=t.metadata,
                    probs=probs,
                    live=t.key in live,
                )
                if t.split != "test" or not t.options:
                    emit(output, base | {"excluded": t.split if t.split != "test" else "no-candidates"})
                    continue
                p = problem(t, probs)
                outcomes = []
                for b in (0, 1, 2, 3):
                    for method in ("complete", "resolve", "fixed", "random", "entropy", "uniform"):
                        instance = problem(t, (0.5,) * 6) if method == "uniform" else p
                        row = simulate(
                            instance, t.world, "complete" if method == "uniform" else method, b, t.key
                        )
                        if row["choice"] is not None:
                            row["effect"] = t.commit(row["choice"])
                            require(row["effect"]["valid"], "Verification disagrees with the verdict")
                        outcomes.append(dict(method=method, budget=b, **row))
                emit(output, base | {"arms": outcomes})
            print(domain, len(tasks), len(live))


if __name__ == "__main__":
    main()
