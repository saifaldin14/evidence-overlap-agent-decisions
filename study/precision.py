"""Exact paired binary planning sensitivity for a single model, one unit per task family."""

from math import comb
from functools import cache
from pathlib import Path
import csv


@cache
def cutoff(k):
    # Lower-tail cutoff at two-sided 0.025 (one tail 1/80).
    terms = 0
    for j in range(k // 2 + 1):
        terms += comb(k, j)
        if 80 * terms > (1 << k):
            return j - 1
    raise AssertionError(k)


def binomial(n, p):
    if p == 1:
        return [0] * n + [1]
    return [comb(n, j) * p**j * (1 - p) ** (n - j) for j in range(n + 1)]


@cache
def conditional(k, q):
    threshold = cutoff(k)
    if threshold < 0:
        return 0
    return sum(v for j, v in enumerate(binomial(k, q)) if j <= threshold or j >= k - threshold)


def power(n, d, effect=0.10):
    assert 0 < effect <= d
    q = (1 + effect / d) / 2
    return sum(p * conditional(k, q) for k, p in enumerate(binomial(n, d)))


def minimum(d):
    for n in range(1, 601):
        if power(n, d) >= 0.8:
            return n
    raise ValueError(d)


if __name__ == "__main__":
    with (Path(__file__).parent / "raw/precision.csv").open("x") as out:
        writer = csv.writer(out)
        writer.writerow(["discordance", "target", "minimum_families", "power_117", "power_120"])
        for d in (0.1, 0.11, 0.12, 0.13, 0.14, 0.15, 0.2, 0.3, 0.4, 0.5):
            n = minimum(d)
            row = [d, 0.1, n, power(117, d), power(120, d)]
            print(row)
            writer.writerow(row)
