import io
import itertools
import json
import operator
import re
import tarfile
import tempfile
from contextlib import contextmanager, redirect_stdout
from pathlib import Path

from transfer import DATA
from add_coupon_to_cart import AddCouponToCartTool
from add_product_to_cart import AddProductToCartTool
from calculate_transport_time_tool import CalculateTransportTimeTool
from evaluate_calendar_scheduling import compute_solve_rate
from evaluation_pipeline import evaluate_single_case

HERE = DATA
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
OPS = {"=": operator.eq, "<": operator.lt, ">": operator.gt, "~": lambda x, y: y in x}
# Manually transcribed development constraints, without IDs or target values
TASKS = {
    1: [
        [("brand", "=", "Nike"), ("color", "=", "Orange"), ("1_star", "<", 10), ("4_star", ">", 300)],
        [
            ("brand", "=", "Puma"),
            ("name", "=", "Men's Puma RS-X Reinvention Classic White Sneakers"),
            ("days", "<", 2),
            ("total_reviews", ">", 3000),
            ("2_star", "<", 30),
        ],
        [("suitable_season", "=", "All Seasons"), ("days", "<", 2), ("2_star", "<", 30)],
        [
            ("name", "=", "Men's Aerios FL 2 GTX Trail Shoe"),
            ("color", "=", "Gold"),
            ("5_star", ">", 200),
            ("1_star", "<", 5),
        ],
        [
            ("suitable_season", "=", "Summer"),
            ("brand", "=", "Vans"),
            ("5_star", ">", 250),
            ("1_star", "<", 5),
        ],
    ],
    2: [
        [
            ("brand", "=", "Timberland"),
            ("1_star", "<", 10),
            ("monthly", ">", 350),
            ("name", "~", "Henley Top"),
        ],
        [("brand", "=", "Ralph Lauren"), ("days", "<", 3), ("average_score", ">", 4.5)],
        [
            ("brand", "=", "Arc'teryx"),
            ("days", "<", 2),
            ("5_star", ">", 300),
            ("total", ">", 1900),
            ("target_demographic", "=", "Women"),
        ],
        [
            ("monthly", ">", 200),
            ("color", "=", "Black"),
            ("2_star", "<", 10),
            ("average_score", ">", 4.5),
        ],
        [
            ("total_reviews", ">", 350),
            ("size", "=", "XL"),
            ("2_star", "<", 5),
            ("name", "~", "Tech Base Layer"),
        ],
        [
            ("color", "=", "Beige"),
            ("days", "<", 3),
            ("target_demographic", "=", "Women"),
            ("stock_quantity", ">", 300),
            ("2_star", "<", 10),
        ],
    ],
    3: [
        [("average_score", ">", 4.5), ("days", "<", 2), ("5_star", ">", 250), ("1_star", "<", 5)],
        [("stock_quantity", ">", 200), ("size", "=", "39"), ("name", "~", "Canvas Low-Top Sneakers")],
        [("5_star", ">", 300), ("total", ">", 3000), ("days", "<", 2), ("size", "=", "XL")],
        [
            ("monthly", ">", 350),
            ("total_reviews", ">", 600),
            ("name", "~", "Heritage Leather Ankle Boots"),
        ],
    ],
}


def minutes(t):
    h, m = map(int, t.split(":"))
    return 60 * h + m


def time_string(m):
    return f"{m//60}:{m%60:02d}"


def calendar(i):
    item = json.loads((HERE / "calendar.json").read_text())[f"calendar_scheduling_example_{i}"]
    text = item["prompt_0shot"].split("TASK:")[-1]
    rows = text.split("existing schedules for everyone")[1].split("\n\n", 1)[0].splitlines()[1:]
    assert len(rows) == int(item["num_people"])
    blocked = {}
    for row in rows:
        for day, spans in re.findall(r"(\w+day) during ([0-9: ,to]+)", row):
            for a, b in re.findall(r"([0-9]+:\d+) to ([0-9]+:\d+)", spans):
                blocked.setdefault(day, []).append((minutes(a), minutes(b)))
    duration = int(float(item["duration"]) * 60)

    def free(d, s):
        if i == 700 and d in ("Tuesday", "Wednesday"):
            return False
        if i == 800 and (d != "Tuesday" or s < 780):
            return False
        if i == 900 and d == "Friday":
            return False
        return not any(a < s + duration and b > s for a, b in blocked.get(d, []))

    possible = [
        (d, s)
        for d in DAYS[: int(item["num_days"])]
        for s in range(540, 1021 - duration, 30)
        if free(d, s)
    ]
    d, s = possible[0]
    label = f"{d}, {time_string(s)} - {time_string(s+duration)}"
    score = compute_solve_rate([label], [item["golden_plan"]])
    assert score == 1, (i, label, item["golden_plan"])
    return possible, free


@contextmanager
def shop(i):
    with tempfile.TemporaryDirectory() as folder, tarfile.open(HERE / f"shop{i}.gz") as arc:
        root = Path(folder)
        for name in ("cart.json", "products.jsonl", "validation_cases.json", "user_info.json"):
            raw = arc.extractfile(f"database_level{i}/case_1/{name}").read()
            (root / name).write_bytes(raw)
        cfg = {"database_path": folder}
        user = json.loads((root / "user_info.json").read_text())
        tool = CalculateTransportTimeTool(cfg)

        def product(k, p):
            with redirect_stdout(io.StringIO()):
                label = tool.call(
                    {"product_id": k, "destination_address": user["shipping_addresses"]["province"]}
                )
            days = json.loads(label)["estimated_delivery_days"]
            return p | p["rating"] | p["rating"]["distribution"] | p["sales_volume"] | {"days": days}

        items = {k: product(k, p) for k, p in tool.products_map.items()}
        assert len(items) == len((root / "products.jsonl").read_text().splitlines())

        def eligible(p, rule):
            return p["stock_quantity"] > 0 and all(OPS[op](p[field], v) for field, op, v in rule)

        sets = [[k for k, p in items.items() if eligible(p, rule)] for rule in TASKS[i]]
        baskets = [xs for xs in itertools.product(*sets) if len(set(xs)) == len(xs)]

        def price(xs):
            total = sum(items[k]["price"] for k in xs)
            allowed = user["coupons"]
            best = (total, ())
            for quantities in itertools.product(*(range(n + 1) for n in allowed.values())):
                pairs = [(name, n) for name, n in zip(allowed, quantities) if n]
                counts = [
                    tuple(int(x.replace(",", "")) * n for x in re.findall(r"¥([\d,]+)", name))
                    for name, n in pairs
                ]
                if sum(y for _, y in counts) <= total:
                    best = min(best, (total - sum(x for x, _ in counts), tuple(pairs)))
            return best

        def submit(xs):
            original = arc.extractfile(f"database_level{i}/case_1/cart.json").read()
            (root / "cart.json").write_bytes(original)
            add = AddProductToCartTool(cfg)
            for k in xs:
                assert "error" not in json.loads(add.call({"product_id": k, "quantity": 1}))
            cost, coupons = price(xs)
            apply = AddCouponToCartTool(cfg)
            for code, n in coupons:
                assert "error" not in json.loads(apply.call({"coupon_name": code, "quantity": n}))
            cart = json.loads((root / "cart.json").read_text())
            ids = tuple(p["product_id"] for p in cart["items"])
            assert ids == tuple(xs) and cart["summary"]["total_price"] == cost
            valid = (
                len(xs) == len(sets)
                and len(set(xs)) == len(xs)
                and all(items[k]["stock_quantity"] > 0 for k in xs)
                and any(set(xs) == set(b) for b in baskets)
                and (i != 3 or cost == min(price(b)[0] for b in baskets))
            )
            (root / "messages.json").write_text(
                '{"messages":[{"role":"assistant","content":"finished"}]}'
            )
            with redirect_stdout(io.StringIO()):
                score = evaluate_single_case(root)["case_score"]
            return valid, score

        assert baskets, [len(v) for v in sets]
        best = min(baskets, key=price)
        yield best, items, submit, len(baskets)


if __name__ == "__main__":
    for i in (0, 600, 700, 800, 900):
        possible, free = calendar(i)
        print("calendar", i, "feasible slots", len(possible), "official exact match true")
    for i in (1, 2, 3):
        with shop(i) as (basket, items, submit, n):
            valid = submit(basket)
            spare = next(k for k in items if k not in basket and items[k]["stock_quantity"] > 0)
            print(
                "shop",
                i,
                "baskets",
                n,
                "constraint/official",
                valid,
                "extra",
                submit(basket + (spare,)),
                "missing",
                submit(basket[:-1]),
            )
