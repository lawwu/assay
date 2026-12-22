"""Keys inside a table and references between tables."""

from __future__ import annotations

import numpy as np
import pandas as pd

from assay.config import Reference, Settings
from assay.gatherers.base import HEURISTIC, MEASURED, Finding, Findings
from assay.gatherers.tables import Table, Tables, is_id_name, words
from assay.measures.base import at_rows, measure, positions
from assay.measures.hashing import row_hash


@measure("key")
def key(tables: Tables, s: Settings) -> Findings:
    out = Findings()
    for t in tables:
        if not t.key:
            out.notes.append(f"{t.name}: no key declared and none could be guessed")
            continue
        out.checked += 1
        basis = HEURISTIC if t.key_guessed else MEASURED
        name = " + ".join(t.key)
        empty = np.zeros(t.n, dtype=bool)
        for c in t.key:
            empty |= t.columns[c].raw.isna().to_numpy()
        if empty.any():
            n = int(empty.sum())
            out.items.append(Finding(t.name, name, "rows with an empty key", n / t.n, basis, n,
                                     at_rows(t, [], positions(empty), s)))
        h = pd.Series(row_hash(t, t.key))
        repeat = h.duplicated().to_numpy() & ~empty
        if repeat.any():
            n = int(repeat.sum())
            guess = " (assay guessed this is the key)" if t.key_guessed else ""
            out.items.append(Finding(t.name, name, f"rows repeating an earlier key{guess}",
                                     n / t.n, basis, n,
                                     at_rows(t, t.key, positions(repeat), s)))
    return out


def _as_text(t: Table, column: str) -> pd.Series:
    """Values comparable across tables: 7, 7.0 and "7" are the same reference."""
    c = t.columns[column]
    if c.kind == "numeric" and c.whole:
        out = c.values.astype("Float64").astype("Int64").astype("string")
    else:
        out = c.raw.astype("string").str.strip()
    return out


def _joined(t: Table, columns: list[str]) -> pd.Series:
    parts = [_as_text(t, c) for c in columns]
    out = parts[0]
    for p in parts[1:]:
        out = out + "\x1f" + p
    return out


def _guess(tables: Tables) -> list[Reference]:
    """`customer_id` in orders points at customers when customers has that column (or `id`)
    as its key. Tables that are two sides of a split do not refer to each other."""
    out = []
    for parent in tables:
        if len(parent.key) != 1:
            continue
        pk = parent.key[0]
        if parent.columns[pk].distinct < 0.95 * parent.n:
            continue
        singular = words(parent.name)[-1].rstrip("s") if words(parent.name) else ""
        for child in tables:
            if child is parent or {child.name, parent.name} == set(tables.split or ()):
                continue
            for name in child.columns:
                w = words(name)
                same = name == pk and words(pk) != ["id"]
                by_table = words(pk) == ["id"] and is_id_name(name) and w[:-1] == [singular]
                if (same or by_table) and child.key != [name]:
                    out.append(Reference(child.name, [name], parent.name, [pk]))
    return out


@measure("references")
def references(tables: Tables, s: Settings) -> Findings:
    out = Findings()
    for r in s.references:
        for name, cols in ((r.table, r.columns), (r.to_table, r.to_columns)):
            t = tables.tables.get(name)
            if t is None or not set(cols) <= set(t.columns):
                raise ValueError(f"[[references]] names {name}.{'+'.join(cols)}, which is not "
                                 "in the data")
    declared = {(r.table, tuple(r.columns)) for r in s.references}
    guessed = [r for r in _guess(tables) if (r.table, tuple(r.columns)) not in declared]
    for r, basis in [(r, MEASURED) for r in s.references] + [(r, HEURISTIC) for r in guessed]:
        child, parent = tables.tables[r.table], tables.tables[r.to_table]
        have, known = _joined(child, r.columns), _joined(parent, r.to_columns)
        lost = have.notna() & ~have.isin(known.dropna().unique())
        name = " + ".join(r.columns)
        target = f"{r.to_table}.{'+'.join(r.to_columns)}"
        share = float(lost.sum() / max(have.notna().sum(), 1))
        if basis == HEURISTIC and share > 0.5:
            continue  # more misses than hits: the guess is what is wrong
        out.checked += 1
        if basis == HEURISTIC:
            out.notes.append(f"guessed that {r.table}.{name} refers to {target}")
        if lost.any():
            n = int(lost.sum())
            distinct = int(have[lost].nunique())
            out.items.append(Finding(
                r.table, name, f"rows whose value is not in {target} ({distinct:,} distinct)",
                share, basis, n, at_rows(child, r.columns, positions(lost), s)))
    return out
