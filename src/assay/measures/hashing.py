"""Row hashes that compare many columns at once, and how often a match is just chance.

A row's hash is a weighted sum of its columns' 64-bit hashes, so leaving one column out is a
subtraction. That is what makes "rows alike in all but one column" cheap on a million rows.
Two different rows sharing a 64-bit hash by accident is about 1 in 40 million at that size.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd
from pandas import util

from assay.gatherers.tables import Column, Table

# pandas types this function as a plain object.
hash_array: Callable[..., np.ndarray] = util.hash_array  # ty: ignore[invalid-assignment]
BIG = 2**53  # past this a float cannot hold every whole number


def column_hash(c: Column, loose: bool = False) -> np.ndarray:
    """Hash a column's values. `loose` ignores case, outer spaces and digits past the 4th.

    The exact hash is kept, 8 bytes a row, because most checks that compare rows need it."""
    if loose:
        return _hash(c, loose=True)
    if c.hashed is None:
        c.hashed = _hash(c, loose=False)
        c.hashed.flags.writeable = False  # shared, so nobody may change it in place
    return c.hashed


def _hash(c: Column, loose: bool) -> np.ndarray:
    # Text that would not parse as the column's kind must still tell rows apart.
    kind = "text" if c.stray is not None and len(c.stray) and not loose else c.kind
    if kind == "numeric":
        raw = c.raw
        if pd.api.types.is_integer_dtype(raw) and not loose and raw.isna().sum() == 0 \
                and raw.abs().max() >= BIG:
            return hash_array(raw.to_numpy(dtype="int64"))
        v = c.values.to_numpy(dtype="float64", na_value=np.nan)
        if loose:
            with np.errstate(all="ignore"):
                scale = 10.0 ** (3 - np.floor(np.log10(np.abs(v))))
                rounded = np.round(v * scale) / scale
            v = np.where(np.isfinite(rounded), rounded, v)
        return hash_array(v + 0.0)  # + 0.0 turns -0.0 into 0.0
    if kind == "datetime":
        return hash_array(c.values.to_numpy(dtype="datetime64[us]").astype("int64"))
    codes, uniques = pd.factorize(c.raw)
    text = pd.Series(uniques).astype(str)
    if loose:
        text = text.str.strip().str.casefold()
    hashed = hash_array(text.to_numpy(dtype=object), categorize=False)
    return np.append(hashed, np.uint64(0))[np.where(codes < 0, len(hashed), codes)]


def weight(name: str) -> np.uint64:
    """An odd number fixed by the column's name, so the same columns in two tables agree."""
    return hash_array(np.array([name], dtype=object))[0] | np.uint64(1)


def row_hash(t: Table, columns: Iterable[str], loose: bool = False,
             names: Iterable[str] | None = None) -> np.ndarray:
    cols = list(columns)
    total = np.zeros(t.n, dtype="uint64")
    for c, name in zip(cols, names or cols, strict=True):
        total += column_hash(t.columns[c], loose) * weight(name)
    return total


SAMPLE = 20_000  # rows for estimating how columns move together


def match_odds(t: Table, columns: Iterable[str]) -> float:
    """The chance that two unrelated rows agree on all these columns.

    Multiplying each column's own odds would be far too low when columns move together: two
    aircraft of one model also share a maker, seats and engines. So each column counts only for
    what it adds given the one earlier column it follows most closely (a Chow-Liu tree).
    Estimated on rows with exact repeats removed, so that real duplicates don't excuse
    themselves. It is still a floor: it sees pairs of columns, not larger groups."""
    if "odds" not in t.cache:
        t.cache["odds"] = _pair_odds(t)
    alone, both = t.cache["odds"]
    odds, earlier = 1.0, []
    for c in sorted(columns, key=lambda c: (alone[c], c)):
        given = [both[frozenset((c, e))] / alone[e] for e in earlier if frozenset((c, e)) in both]
        odds *= min(1.0, max([alone[c], *given]))
        earlier.append(c)
    return odds


def _pair_odds(t: Table) -> tuple[dict[str, float], dict[frozenset[str], float]]:
    names = list(t.columns)
    first = np.flatnonzero(~pd.Series(row_hash(t, names)).duplicated().to_numpy())
    if len(first) > SAMPLE:
        first = np.sort(np.random.default_rng(0).choice(first, SAMPLE, replace=False))
    n = len(first)
    pairs = max(n * (n - 1), 1)

    def agree(codes: np.ndarray) -> float:
        k = np.bincount(codes)
        return max(float((k * (k - 1.0)).sum()), 1.0) / pairs

    codes = {c: pd.factorize(t.columns[c].raw.iloc[first], use_na_sentinel=False)[0]
             for c in names}
    size = {c: int(v.max(initial=0)) + 1 for c, v in codes.items()}
    alone = {c: agree(v) for c, v in codes.items()}
    # Only columns whose values recur say anything about what moves with them. In a nearly
    # unique column the only matching rows are the duplicates being looked for.
    coarse = [c for c in names if 1 < size[c] <= n / 5][:60]
    both = {}
    for i, a in enumerate(coarse):
        for b in coarse[i + 1:]:
            joint = pd.factorize(codes[a].astype("int64") * size[b] + codes[b])[0]
            both[frozenset((a, b))] = agree(joint)
    return alone, both


def chance_pairs(t: Table, columns: Iterable[str], others: int | None = None) -> float:
    """Pairs of rows that would match by chance. `others`: against that many outside rows."""
    pairs = t.n * others if others is not None else t.n * (t.n - 1) / 2
    return pairs * match_odds(t, columns)
