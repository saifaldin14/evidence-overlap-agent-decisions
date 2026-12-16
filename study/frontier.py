"""Finite monotone action problems. Bit i records one elementary requirement."""

import hashlib
import itertools
import json
import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = ROOT / "raw"


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def sha(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path: Path):
    return json.loads(path.read_bytes())


def dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")


def emit(out, obj) -> None:
    out.write(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")


def records(path: Path):
    with path.open() as source:
        for line in source:
            yield json.loads(line)


require(
    sha(ROOT / "design.json") == "22ff48191338cf55b29739d98dcdcf47e6a4c170fd0e31204d4a390f7b9d6979",
    "Study design changed",
)
DESIGN = load(ROOT / "design.json")


def code(*parts) -> int:
    obj = json.dumps([DESIGN["seed"], *parts], sort_keys=True)
    return int(hashlib.sha256(obj.encode()).hexdigest()[:15], 16)


@dataclass(frozen=True)
class Problem:
    probs: tuple[float, ...]
    plans: tuple[int, ...]
    queries: tuple[tuple[int, int], ...]

    def __post_init__(self):
        extent = 1 << len(self.probs)
        require(bool(self.plans) and all(0 < m < extent for m in self.plans), "Bad plans")
        require(all(c > 0 and 0 < q < extent for q, c in self.queries), "Bad query")
        require(all(0 < p < 1 for p in self.probs), "Prior lacks full support")


def decide(plans, seen, yes):
    if any(a & yes == a for a in plans):
        return "P"
    return "R" if all(a & (seen ^ yes) for a in plans) else "D"


def subsets(mask):
    k = mask
    while True:
        yield k
        if not k:
            break
        k = (k - 1) & mask


def answers(p, mask):
    bits = [i for i in range(len(p.probs)) if mask & (1 << i)]
    for a in subsets(mask):
        yield a, math.prod(p.probs[i] if a & (1 << i) else 1 - p.probs[i] for i in bits)


def scores(p, seen, yes, q):
    pos, neg = 0.0, 0.0
    for a, w in answers(p, q & ~seen):
        value = decide(p.plans, seen | q, yes | a)
        if value == "P":
            pos += w
        elif value == "R":
            neg += w
    return pos, neg


def policy(p, strategy, key, seen=0, yes=0, budget=1, weight=1):
    available = [(q, c) for q, c in p.queries if c <= budget and q & ~seen]
    if not available:
        return 0

    def priority(pair):
        q, c = pair
        if strategy == "random":
            return code(key, q)
        if strategy == "fixed":
            return 0
        if strategy == "entropy":
            return sum(-w * math.log2(w) for _, w in answers(p, q & ~seen)) / c
        pos, neg = scores(p, seen, yes, q)
        if strategy == "resolve":
            return round(pos + weight * neg, 12)
        if strategy == "complete":
            return round(pos, 12)
        raise ValueError(strategy)

    return max(available, key=priority)[0]


def adaptive(p, budget):
    """Exact optimum over admissible history trees; no actual world argument."""

    @cache
    def value(seen, yes, left):
        d = decide(p.plans, seen, yes)
        if d != "D":
            return float(d == "P"), 0
        winner = (0.0, 0)
        for q, c in p.queries:
            if c > left or not q & ~seen:
                continue
            success = sum(w * value(seen | q, yes | a, left - c)[0] for a, w in answers(p, q & ~seen))
            if success > winner[0]:
                winner = success, q
        return winner

    result = value(0, 0, budget)
    value.cache_clear()
    return result


def optimum(p, budget):
    return adaptive(p, budget)[0]


def unions(p, budget):
    best = {0: 0}
    for q, c in p.queries:
        for mask, v in list(best.items()):
            if v + c <= budget:
                best[mask | q] = min(v + c, best.get(mask | q, budget + 1))
    return [s for s in best if not any(s != t and s & t == s for t in best)]


def hindsight(p, budget):
    affordable = unions(p, budget)
    return sum(
        w
        for a, w in answers(p, (1 << len(p.probs)) - 1)
        if any(decide(p.plans, q, a & q) == "P" for q in affordable)
    )


def sequence(p, budget):
    return max(scores(p, 0, 0, q)[0] for q in unions(p, budget))


def simulate(p, world, method, budget, key):
    seen, yes, left = 0, 0, budget
    trace = []
    while decide(p.plans, seen, yes) == "D" and left:
        q = policy(p, method, key, seen, yes, left)
        if not q:
            break
        seen |= q
        yes |= q & world
        left -= dict(p.queries)[q]
        trace.append(q)
    choice = next((j for j, plan in enumerate(p.plans) if plan & yes == plan), None)
    return {
        "query": trace,
        "spent": budget - left,
        "decision": decide(p.plans, seen, yes),
        "choice": choice,
    }
