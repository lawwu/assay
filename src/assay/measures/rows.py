"""Measurements that compare rows with each other: repeats, near repeats, label conflicts."""

from __future__ import annotations

import numpy as np
import pandas as pd

from assay.config import Settings
from assay.gatherers.base import HEURISTIC, MEASURED, Finding, Findings
from assay.gatherers.tables import Table, Tables, is_id_name, is_row_number
from assay.measures.base import measure, show
from assay.measures.columns import copies_of_label, is_class
from assay.measures.hashing import chance_pairs, column_hash, row_hash, weight


def _pairs(hashes: np.ndarray, mask: np.ndarray, limit: int = 3) -> list[tuple[int, int]]:
    """For the first few rows in `mask`, the row and the first other row with its hash."""
    first = pd.Series(np.arange(len(hashes))).groupby(hashes).transform("first").to_numpy()
    out = []
    for i in np.flatnonzero(mask):
        if first[i] != i:
            out.append((int(first[i]), int(i)))
        if len(out) == limit:
            break
    return out


def _odds(expected: float) -> str:
    return f"about {expected:,.0f}" if expected >= 1 else "under 1"


@measure("duplicates")
def duplicates(tables: Tables, s: Settings) -> Findings:
    """Rows identical in every column, and rows identical in all but the key."""
    out = Findings()
    for t in tables:
        if t.n < 2:
            continue
        out.checked += 1
        cols = list(t.columns)
        total = row_hash(t, cols)
        exact = pd.Series(total).duplicated().to_numpy()
        if exact.any():
            n, chance = int(exact.sum()), chance_pairs(t, cols)
            pairs = "; ".join(f"row {b + 1} repeats row {a + 1}" for a, b in _pairs(total, exact))
            # With a few coarse columns, honest rows repeat. Then a repeat is only a hint.
            basis = MEASURED if chance < 0.1 * n else HEURISTIC
            out.items.append(Finding(
                t.name, "", f"rows identical to an earlier row ({_odds(chance)} expected by "
                "chance)", n / t.n, basis, n, pairs))
        rest = [c for c in cols if c not in t.key and c != t.config.split]
        if t.key and len(rest) >= 4:
            h = row_hash(t, rest)
            dup = pd.Series(h).duplicated().to_numpy() & ~exact
            n, chance = int(dup.sum()), chance_pairs(t, rest)
            if n and chance < 0.1 * n:
                pairs = "; ".join(f"rows {a + 1} and {b + 1}" for a, b in _pairs(h, dup))
                out.items.append(Finding(
                    t.name, "", f"rows identical except for {' + '.join(t.key)} "
                    f"({_odds(chance)} expected by chance)", n / t.n, HEURISTIC, n, pairs))
    return out


@measure("near_duplicates")
def near_duplicates(tables: Tables, s: Settings) -> Findings:
    """Rows alike in all but one column, or alike once case, spaces and tiny differences in
    numbers are ignored. The key is left out. The time must match: the same reading at a new
    time is not a duplicate."""
    out = Findings()
    for t in tables:
        skip = {*t.key, t.config.split}
        cols = [c for c in t.columns if c not in skip and t.columns[c].distinct > 1]
        if t.n < 2 or len(cols) < 5:
            continue
        out.checked += 1
        exact = pd.Series(row_hash(t, cols)).duplicated(keep=False).to_numpy()
        parts = {c: column_hash(t.columns[c], loose=True) * weight(c) for c in cols}
        total = np.zeros(t.n, dtype="uint64")
        for h in parts.values():
            total += h
        near = np.zeros(t.n, dtype=bool)
        examples: list[str] = []

        def add(h: np.ndarray, varies: str | None, t=t, near=near, exact=exact, cols=cols,
                examples=examples) -> None:
            dup = pd.Series(h).duplicated().to_numpy() & ~exact & ~near
            if not dup.any() or \
                    chance_pairs(t, [c for c in cols if c != varies]) > 0.1 * dup.sum():
                return
            near |= dup
            for a, b in _pairs(h, dup, 2):
                if varies is None:
                    diff = "differ only in case, spaces or the 5th digit"
                else:
                    raw = t.columns[varies].raw
                    diff = (f"differ only in {varies}: {show(t, varies, raw.iloc[a], s)} and "
                            f"{show(t, varies, raw.iloc[b], s)}")
                examples.append(f"rows {a + 1} and {b + 1} {diff}")

        add(total, None)
        for c in cols:
            # The same features with another label are for label-conflicts to report.
            if c not in (t.config.label, t.time_column):
                add(total - parts[c], c)
        if near.any():
            n = int(near.sum())
            more = f"; and {len(examples) - 4} more" if len(examples) > 4 else ""
            out.items.append(Finding(t.name, "", "rows almost identical to another row",
                                     n / t.n, HEURISTIC, n, "; ".join(examples[:4]) + more))
    return out


def feature_columns(t: Table, s: Settings) -> list[str]:
    """The columns a model would learn from: not the label, split, time, key, other ids or a row
    number.
    A copy of the label is left out too, or it would make every label conflict look like two
    different rows."""
    c = t.config
    skip = {c.label, c.split, t.time_column, *t.key, *c.entity,
            *(name for name, _, _ in copies_of_label(t, s))}
    return [n for n, col in t.columns.items()
            if n not in skip and col.kind != "empty" and not is_id_name(n)
            and not is_row_number(col)]


@measure("label_conflicts")
def label_conflicts(tables: Tables, s: Settings) -> Findings:
    """Rows with identical features and different answers."""
    out = Findings()
    for t in tables:
        if not (label := t.config.label):
            continue
        features = feature_columns(t, s)
        c = t.columns[label]
        known = c.raw.notna().to_numpy()
        if not features or not known.any():
            continue
        out.checked += 1
        h = row_hash(t, features)
        frame = pd.DataFrame({"h": h, "y": pd.factorize(c.raw)[0], "row": np.arange(t.n)})[known]
        frame = frame[frame["h"].duplicated(keep=False)]
        groups = frame.groupby("h")
        chance = chance_pairs(t, features)
        if is_class(c):
            split = frame[groups["y"].transform("nunique") > 1]
            if split.empty:
                continue
            sizes = split.groupby(["h", "y"]).size()
            wrong = int(sizes.sum() - sizes.groupby("h").max().sum())
            what = (f"{len(split):,} rows share their features with a row that has another "
                    f"label, so no model can score above {1 - wrong / known.sum():.1%} here")
            pairs = int(sum(n * (n - 1) / 2 for n in split.groupby("h").size()))
            basis = MEASURED if chance < 0.1 * pairs else HEURISTIC
        else:
            y = pd.Series(c.values.to_numpy(dtype=float, na_value=np.nan))
            frame["value"] = y[frame["row"]].to_numpy()
            off = (frame["value"] - groups["value"].transform("median")).abs() > y.std()
            split = frame[frame["h"].isin(frame.loc[off, "h"])]
            if split.empty:
                continue
            wrong, basis = int(off.sum()), HEURISTIC
            what = "rows with identical features and answers over one standard deviation apart"
        examples = []
        for _, g in list(split.groupby("h", sort=False))[:3]:
            seen = g.drop_duplicates("y").head(3)["row"]
            examples.append("rows " + ", ".join(
                f"{i + 1} ({show(t, label, c.raw.iloc[i], s)})" for i in seen))
        out.items.append(Finding(t.name, label, what, wrong / int(known.sum()), basis,
                                 wrong, "; ".join(examples)))
        left_out = [n for n in t.columns if n not in features and n != label
                    and t.columns[n].kind != "empty"]
        if left_out:
            out.notes.append(f"{t.name}: features compared without {', '.join(left_out)}")
    return out
