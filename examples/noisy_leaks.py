"""How often assay calls a column a leak, on columns whose nature is known.

    uv run python examples/noisy_leaks.py       # under a minute

Three kinds of column: leaks with some wrong entries, honest predictors that are nearly as strong,
and ones the data alone can't settle. "Before" is the rule that asks only for 90% of the label.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from assay import config
from assay.gatherers.tables import Table, make_column
from assay.measures.leaks import giveaway_columns

Rng = np.random.Generator
SIZES = (400, 1500, 6000)


def flip(r: Rng, y: np.ndarray, p: float) -> np.ndarray:
    return np.where(r.random(len(y)) < p, 1 - y, y)


def yes(r: Rng, n: int, share: float = 0.5) -> np.ndarray:
    return (r.random(n) < share).astype(int)


def flag(p: float, share: float = 0.5):
    def f(r: Rng, n: int):
        y = yes(r, n, share)
        return flip(r, y, p), y
    return f


def late_flag(r: Rng, n: int):
    y = yes(r, n, 0.2)
    return np.where(r.random(n) < 0.05, 0, y), y


def days(r: Rng, n: int):
    y = yes(r, n)
    return np.where(flip(r, y, 0.03) == 1, r.uniform(0, 30, n), r.uniform(31, 400, n)), y


def moved(r: Rng, n: int):
    y = r.integers(0, 4, n)
    return np.where(r.random(n) < 0.05, r.integers(0, 4, n), y), np.array(list("abcd"))[y]


def copied(p: float, skewed: bool):
    def f(r: Rng, n: int):
        y = r.lognormal(0, 1, n) if skewed else r.normal(size=n)
        return np.where(r.random(n) < p, r.permutation(y), y) * 3 + 7, y
    return f


def logistic(slope: float, at: float = 0.0, levels: bool = False, mislabeled: float = 0.0):
    def f(r: Rng, n: int):
        x = r.normal(size=n)
        y = (r.random(n) < 1 / (1 + np.exp(-slope * (x - at)))).astype(int)
        return np.clip(np.round(2 * x), -4, 4) if levels else x, flip(r, y, mislabeled)
    return f


def bells(classes: int, apart: float):
    def f(r: Rng, n: int):
        y = r.integers(0, classes, n)
        return y * apart + r.normal(size=n), np.array(list("abc"))[y]
    return f


def related(r: Rng, n: int):
    y = r.normal(size=n)
    return y + r.normal(0, 0.4, n), y


KINDS: dict[str, dict[str, Callable]] = {
    "leaks with mistakes": {
        "flag, 1% wrong": flag(0.01), "flag, 3% wrong": flag(0.03), "flag, 5% wrong": flag(0.05),
        "flag, 3% wrong, 10% yes": flag(0.03, 0.1), "flag missing 5% of yes": late_flag,
        "days since, 3% wrong": days, "4 classes, 4% wrong": moved,
        "number, 5% wrong": copied(0.05, False), "skewed number, 5% wrong": copied(0.05, True)},
    "honest and strong": {
        "gradual": logistic(6), "steep": logistic(10), "very steep": logistic(16),
        "steep, 10% yes": logistic(10, 1.3), "steep, 9 levels": logistic(12, levels=True),
        "two groups": bells(2, 3.3), "three groups": bells(3, 3.8),
        "related number (r = 0.93)": related},
    "can't be told from the data": {
        "steep, 3% wrong labels": logistic(12, mislabeled=0.03),
        "honest yes/no, 95% right": flag(0.05)},
}


def flagged(make: Callable, seed: int, n: int) -> tuple[bool, bool]:
    x, y = make(np.random.default_rng([seed, n]), n)
    df = pd.DataFrame({"x": x, "y": y})
    t = Table("t", Path("t"), df, config.TableConfig(label="y"))
    t.columns = {c: make_column(c, df[c], 100_000) for c in df}
    s = config.Settings(Path("."))
    suspects, shares = giveaway_columns(t, s)
    if not shares:  # no wrong entry in this draw: an exact copy, which label-copies reports
        return True, True
    return shares[0][0] >= s.limits["leak_skill"], bool(suspects)


if __name__ == "__main__":
    draws = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    print(f"{'flagged, of ' + str(draws) + ' draws':<30}" + "".join(f"{n:>14,} rows" for n in SIZES))
    for group, kinds in KINDS.items():
        print(f"\n{group} (before -> now)")
        for name, make in kinds.items():
            cells = []
            for n in SIZES:
                got = np.array([flagged(make, d, n) for d in range(draws)]).mean(axis=0)
                cells.append(f"{got[0]:>9.0%} -> {got[1]:>4.0%} ")
            print(f"  {name:<28}" + "".join(cells))
