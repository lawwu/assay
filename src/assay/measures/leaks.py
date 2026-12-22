"""Columns, and places in the file, that give the label away."""

from __future__ import annotations

import numpy as np
import pandas as pd

from assay.config import Settings
from assay.gatherers.base import HEURISTIC, Finding, Findings
from assay.gatherers.tables import Table, Tables
from assay.measures.base import measure
from assay.measures.columns import is_class, label_mix
from assay.measures.rows import feature_columns

BINS = 50


def _bins(t: Table, name: str, bins: int = BINS) -> np.ndarray:
    """A column as equal-sized bins, or its categories. Missing is a bin too."""
    c = t.columns[name]
    if c.kind in {"numeric", "datetime"}:
        # rank() orders dates and numbers alike and leaves the missing ones missing.
        return c.values.reset_index(drop=True).rank(pct=True).mul(bins).fillna(0).apply(np.ceil).to_numpy(dtype=int)
    return pd.factorize(c.raw)[0] + 1


def alone(codes: np.ndarray, y: np.ndarray, classes: int | None, half: np.ndarray) -> float:
    """The share of the label's uncertainty that one binned column explains, learning on one half
    of the rows and judged on the other. The same scale as Probe.skill."""
    size, loss, base = int(codes.max(initial=0)) + 1, 0.0, 0.0
    for train in (half, ~half):
        a, b = codes[train], codes[~train]
        if classes is None:
            mean = y[train].mean()
            total = np.bincount(a, y[train] - mean, size)
            guess = mean + total / (np.bincount(a, minlength=size) + 1)
            loss += ((y[~train] - guess[b]) ** 2).sum()
            base += ((y[~train] - mean) ** 2).sum()
        else:
            prior = (np.bincount(y[train], minlength=classes) + 0.5) / (train.sum() + classes / 2)
            table = np.bincount(a * classes + y[train], minlength=size * classes)
            table = table.reshape(size, classes) + prior
            table /= table.sum(axis=1, keepdims=True)
            loss -= np.log(table[b, y[~train]]).sum()
            base -= np.log(prior[y[~train]]).sum()
    return float(1 - loss / base) if base > 0 else 0.0


def _target(t: Table, s: Settings) -> tuple[np.ndarray, np.ndarray, int | None, np.ndarray] | None:
    """Labeled rows (at most sample_rows), their labels as codes or numbers, and a random half."""
    c = t.columns[t.config.label or ""]
    known = np.flatnonzero(c.raw.notna().to_numpy())
    rng = np.random.default_rng(0)
    if len(known) > s.sample_rows:
        known = np.sort(rng.choice(known, s.sample_rows, replace=False))
    if len(known) < 100 or c.distinct < 2:
        return None
    if is_class(c):
        y, names = pd.factorize(c.raw.iloc[known])
        k = len(names)
        if k > 50:
            return None
    elif c.kind == "numeric":
        y, k = c.values.iloc[known].to_numpy(dtype=float), None
        if not np.isfinite(y).all():
            return None
    else:
        return None
    return known, y, k, rng.random(len(known)) < 0.5


def giveaway_columns(t: Table, s: Settings) -> tuple[list[tuple[str, str]], list[tuple[float, str]]]:
    """(column, why) for each suspect, and (share explained alone, column) for every feature."""
    if "giveaways" in t.cache:
        return t.cache["giveaways"]
    suspects, shares = [], []
    if t.config.label and (got := _target(t, s)) is not None:
        rows, y, k, half = got
        bins = int(np.clip(len(rows) / (20 * (k or 2)), 5, BINS))
        for name in feature_columns(t, s):
            c = t.columns[name]
            share = alone(_bins(t, name, bins)[rows], y, k, half)
            shares.append((share, name))
            empty = c.raw.isna().to_numpy()[rows].astype(int)
            by_gap = alone(empty, y, k, half) if c.missing else 0.0
            if by_gap >= s.limits["leak_missing"]:
                why = (f"whether it is filled in explains {by_gap:.0%} of the label; it may be "
                       "filled in after the outcome")
                suspects.append((name, why))
            elif share >= s.limits["leak_skill"]:
                why = (f"explains {share:.0%} of the label by itself; would it be known when the "
                       "prediction is made?")
                suspects.append((name, why))
    t.cache["giveaways"] = suspects, shares
    return suspects, shares


def probe_leaves_out(t: Table, s: Settings) -> list[str]:
    """Suspected leaks, unless someone accepted them: learning from a leak says nothing about the
    rest of the data."""
    fine = {a.column for a in s.accept if a.audit in {"one-column-answers", "label-copies"}
            and a.table in (None, t.name)}
    found = [*(n for n, _ in giveaway_columns(t, s)[0]), *label_mix(t, s)]
    return [n for n in dict.fromkeys(found) if None not in fine and n not in fine]


@measure("giveaways")
def giveaways(tables: Tables, s: Settings) -> Findings:
    """Columns that nearly settle the label alone, or whose being empty largely settles it."""
    out = Findings()
    for t in tables:
        suspects, shares = giveaway_columns(t, s)
        if not shares:
            continue
        out.checked += 1
        out.items += [Finding(t.name, name, why, 1.0, HEURISTIC) for name, why in suspects]
        top = ", ".join(f"{n} {max(v, 0):.0%}" for v, n in sorted(shares, reverse=True)[:5])
        out.notes.append(f"{t.name}: share of the label each column explains alone: {top}")
    return out


@measure("label_order")
def label_order(tables: Tables, s: Settings) -> Findings:
    """Whether a row's place in the file, or its key, predicts its label."""
    out = Findings()
    for t in tables:
        if not t.config.label or (got := _target(t, s)) is None:
            continue
        rows, y, k, half = got
        place = np.arange(t.n)
        if t.time_column:
            when = t.columns[t.time_column].values.rank()
            if abs(when.corr(pd.Series(place, index=when.index))) > 0.9:
                out.notes.append(f"{t.name}: in time order, so left to drift-over-time")
                continue
        out.checked += 1
        look = [("", "the row's place in the file", place * 20 // max(t.n, 1))]
        if len(t.key) == 1 and t.columns[t.key[0]].kind == "numeric":
            look.append((t.key[0], "the key", _bins(t, t.key[0])))
        for column, what, codes in look:
            share = alone(codes[rows], y, k, half)
            if share >= s.limits["order_skill"]:
                out.items.append(Finding(
                    t.name, column, f"{what} explains {share:.0%} of the label", 1.0, HEURISTIC))
    return out
