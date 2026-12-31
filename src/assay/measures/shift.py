"""Whether one part of the data looks like another: held-out like train, new like old."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from assay.config import Settings
from assay.gatherers.base import HEURISTIC, MEASURED, Finding, Findings
from assay.gatherers.tables import Table, Tables, words
from assay.measures.base import measure, show
from assay.measures.hashing import row_hash
from assay.measures.probe import encode, fit_predict, folds
from assay.measures.rows import feature_columns
from assay.measures.splits import Split, splits


def _side(t: Table, name: str, where: np.ndarray) -> pd.Series:
    c = t.columns[name]
    return (c.values if c.kind in {"numeric", "datetime"} else c.raw)[where]


# Columns that tell the date again. The newest rows have a new month; that is not drift.
CALENDAR = {"year", "yr", "month", "mnth", "mon", "day", "week", "quarter", "season", "date"}


def _floats(v: pd.Series) -> np.ndarray:
    if pd.api.types.is_datetime64_any_dtype(v):
        return ((v - pd.Timestamp(0)) / pd.Timedelta(days=1)).to_numpy(dtype=float)
    return v.to_numpy(dtype=float)


def gap(a: pd.Series, b: pd.Series, numbers: bool) -> tuple[float, str]:
    """How differently two samples of a column are spread, from 0 to 1, and in what way.

    Numbers: the Kolmogorov-Smirnov distance, the most any cut-off's share differs. Categories:
    the share of rows that would have to change category (total variation), less what sampling
    alone explains. For both, a change in the share missing counts too. Below the 0.1%
    significance line the answer is 0."""
    n, m = len(a), len(b)
    empty_a, empty_b = float(a.isna().mean()), float(b.isna().mean())
    noise = 1.95 * math.sqrt((n + m) / (n * m))
    a, b = a.dropna(), b.dropna()
    size, how = 0.0, ""
    if len(a) and len(b) and numbers:
        x, z = (np.sort(_floats(v)) for v in (a, b))
        cuts = np.concatenate([x, z])
        order = np.argsort(cuts, kind="stable")  # quick: it merges two sorted runs
        cuts = cuts[order]
        last = np.append(cuts[1:] != cuts[:-1], True)  # of equal values, count after them all
        below = np.cumsum(order < len(x))[last]
        away = below / len(x) - (np.flatnonzero(last) + 1 - below) / len(z)
        size = float(np.abs(away).max())
        how = f"median {np.median(x):.4g} became {np.median(z):.4g}"
        if np.median(x) == np.median(z):
            how = f"average {x.mean():.4g} became {z.mean():.4g}"
    elif len(a) and len(b):
        p, q = a.value_counts(normalize=True), b.value_counts(normalize=True)
        both = pd.concat([p, q], axis=1).fillna(0.0).to_numpy()
        pool = both.mean(axis=1)
        chance = 0.5 * np.sqrt(2 / math.pi * pool * (1 - pool) * (1 / len(a) + 1 / len(b))).sum()
        size = max(0.0, float(np.abs(both[:, 0] - both[:, 1]).sum() / 2) - float(chance))
        names = pd.concat([p, q], axis=1).index
        i = int(np.abs(both[:, 0] - both[:, 1]).argmax())
        name = f"{names[i]:g}" if isinstance(names[i], (int, float)) else repr(str(names[i]))
        how = f"{name} went from {both[i, 0]:.0%} to {both[i, 1]:.0%} of rows"
    if abs(empty_a - empty_b) > size:
        size, how = abs(empty_a - empty_b), f"missing went from {empty_a:.0%} to {empty_b:.0%}"
    return (size, how) if size > noise else (0.0, "")


def _compare(place: str, old: tuple[Table, np.ndarray], new: tuple[Table, np.ndarray],
             names: list[str], what: str, s: Settings, out: Findings) -> None:
    for name in names:
        a, b = old[0].columns[name], new[0].columns[name]
        if a.kind != b.kind or a.kind in {"text", "empty"}:
            continue
        out.checked += 1
        # A whole number with a few values is as good as a category, and reads better as one.
        few = a.whole and max(a.distinct, b.distinct) <= 20
        size, how = gap(_side(old[0], name, old[1]), _side(new[0], name, new[1]),
                        a.kind in {"numeric", "datetime"} and not few)
        if size <= s.tolerances["shift"][0]:
            continue
        hide = not s.examples or name in old[0].personal
        label = " (the label)" if name == old[0].config.label else ""
        out.items.append(Finding(place, name, f"{what}{label}", size, HEURISTIC,
                                 examples="(hidden)" if hide else how))


def _shared(sp: Split, s: Settings) -> list[str]:
    held = set(feature_columns(sp.test, s))
    names = [c for c in feature_columns(sp.train, s) if c in held and c != sp.column
             and sp.train.columns[c].kind == sp.test.columns[c].kind]
    return names


@measure("split_shift")
def split_shift(tables: Tables, s: Settings) -> Findings:
    found, notes = splits(tables)
    out = Findings(notes=notes)
    for sp in found:
        if min(sp.in_train.sum(), sp.in_test.sum()) < 50:
            continue
        label = sp.train.config.label
        names = _shared(sp, s) + ([label] if label and label in sp.test.columns else [])
        _compare(sp.place, (sp.train, sp.in_train), (sp.test, sp.in_test), names,
                 "spread differently in held-out rows than in train", s, out)
    return out


@measure("split_unseen")
def split_unseen(tables: Tables, s: Settings) -> Findings:
    """Held-out categories train never had, and held-out numbers outside train's range."""
    found, notes = splits(tables)
    out = Findings(notes=notes)
    for sp in found:
        for name in _shared(sp, s):
            a, b = sp.train.columns[name], sp.test.columns[name]
            train, test = _side(sp.train, name, sp.in_train).dropna(), \
                _side(sp.test, name, sp.in_test)
            if a.kind not in {"category", "numeric"} or train.empty or test.empty:
                continue
            out.checked += 1
            if a.kind == "category":
                new = test.notna() & ~test.isin(train.unique())
                text = ", ".join(show(sp.test, name, v, s) for v in test[new].unique()[:4])
                what = f"held-out rows with a value train never has ({test[new].nunique():,} values)"
            else:
                low, high = train.min(), train.max()
                new = (test < low) | (test > high)
                text = (f"train runs from {show(sp.train, name, low, s)} to "
                        f"{show(sp.train, name, high, s)}")
                what = "held-out rows outside the range train covers"
            n = int(new.sum())
            # A few new extremes are expected: about 2 rows in (train rows + 1).
            if n > 3 * (2 * len(test) / (len(train) + 1) + 1) or (a.kind == b.kind == "category"
                                                                 and n):
                out.items.append(Finding(sp.place, name, what, n / len(test), MEASURED, n, text))
    return out


@measure("split_told_apart")
def split_told_apart(tables: Tables, s: Settings) -> Findings:
    """Can a probe tell held-out rows from training rows? If so, they differ in some way, even
    one that no single column shows. (Rabanser et al., 2019, call this a domain classifier.)"""
    found, notes = splits(tables)
    out = Findings(notes=notes)
    rng = np.random.default_rng(0)
    for sp in found:
        names = [c for c in _shared(sp, s) if sp.train.columns[c].kind != "text"]
        sides = [(sp.train, np.flatnonzero(sp.in_train)), (sp.test, np.flatnonzero(sp.in_test))]
        if not names or min(len(r) for _, r in sides) < 200:
            continue
        cap = int(s.limits["probe_rows"]) // 2
        sides = [(t, r if len(r) <= cap else rng.choice(r, cap, replace=False)) for t, r in sides]
        out.checked += 1
        x = encode(sides, names)
        y = np.repeat([0, 1], [len(r) for _, r in sides])
        fold = folds(np.concatenate([row_hash(t, names)[r] for t, r in sides]), rng)
        guess = np.zeros(len(y))
        for f in np.unique(fold):
            held = fold == f
            guess[held] = fit_predict(2, x[~held], y[~held], x[held])[0][:, 1]
        from sklearn.metrics import roc_auc_score  # slow to import; often not needed

        auc = float(roc_auc_score(y, guess))
        text = (f"given one row of each, a probe picks the held-out one {auc:.0%} of the time "
                "(50% is chance)")
        out.notes.append(f"{sp.place}: {text}")
        if auc > 0.5:
            out.items.append(Finding(sp.place, "", text, 2 * auc - 1, HEURISTIC))
    return out


@measure("drift")
def drift(tables: Tables, s: Settings) -> Findings:
    """The newest fifth of a labeled table against everything before it."""
    out = Findings()
    found, _ = splits(tables)
    for t in tables:
        if not t.config.label or not t.time_column or t.n < 500:
            continue
        when = t.columns[t.time_column].values
        good = (when.notna() & (when <= pd.Timestamp(s.now))).to_numpy(copy=True)
        for sp in found:
            if sp.train is t and sp.test is t and good.any():
                end = when[sp.in_train & good].max()
                if ((when > end).to_numpy() & sp.in_test).sum() > 0.9 * sp.in_test.sum():
                    out.notes.append(f"{t.name}: the split is by time, so train against held-out "
                                     "already answers this")
                    good[:] = False
        if good.sum() < 500:
            continue
        cut = when[good].quantile(0.8)
        new = good & (when > cut).to_numpy()
        old = good & ~new
        if new.sum() < 50:
            continue
        out.notes.append(f"{t.name}: the newest fifth starts {show(t, t.time_column, cut, s)}")
        names = [c for c in feature_columns(t, s) if not CALENDAR & set(words(c))]
        _compare(t.name, (t, old), (t, new), [*names, t.config.label],
                 "spread differently in the newest fifth than before it", s, out)
    return out
