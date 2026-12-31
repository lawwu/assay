"""Train/test splits: what sits on both sides. Works on a split column or on two files."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from assay.config import Settings
from assay.gatherers.base import HEURISTIC, MEASURED, Finding, Findings
from assay.gatherers.tables import Table, Tables, is_id_name
from assay.measures.base import at_rows, measure, positions, show
from assay.measures.hashing import chance_pairs, column_hash, row_hash, weight
from assay.measures.rows import feature_columns

HELD_OUT = {"test", "testing", "val", "valid", "validation", "dev", "holdout", "eval"}


@dataclass
class Split:
    train: Table
    test: Table
    in_train: np.ndarray
    in_test: np.ndarray
    column: str | None  # the split column, when one table holds both sides

    @property
    def place(self) -> str:
        return self.train.name if self.column else f"{self.train.name} / {self.test.name}"


def splits(tables: Tables) -> tuple[list[Split], list[str]]:
    out, notes = [], []
    if tables.split:
        train, test = (tables.tables[n] for n in tables.split)
        out.append(Split(train, test, np.ones(train.n, bool), np.ones(test.n, bool), None))
        if tables.split_guessed:
            notes.append(f"read {train.name} and {test.name} as a split, going by their names")
    for t in tables:
        column = t.config.split
        if column is None:
            for c in t.columns.values():
                if c.kind == "category" and c.distinct <= 4:
                    seen = {str(v).strip().casefold() for v in c.raw.dropna().unique()}
                    if "train" in seen and seen - {"train"} and seen - {"train"} <= HELD_OUT:
                        column = c.name
                        notes.append(f"read {t.name}.{column} as the split, going by its values")
        if column is None:
            continue
        codes, names = pd.factorize(t.columns[column].raw)  # a few values: tidy each only once
        tidy = pd.Series(names).astype("string").str.strip().str.casefold()
        side = tidy.reindex(codes).reset_index(drop=True)  # missing has code -1, so stays missing
        trained = side.isin(["train", "training"])
        if not trained.any():
            biggest = side.value_counts().index[0]
            trained = side == biggest
            notes.append(f"no {t.name}.{column} value is called train; took {biggest!r}")
        trained = trained.fillna(False).to_numpy(dtype=bool)
        out.append(Split(t, t, trained, side.notna().to_numpy(dtype=bool) & ~trained, column))
    return out, notes


@measure("split_rows")
def split_rows(tables: Tables, s: Settings) -> Findings:
    found, notes = splits(tables)
    out = Findings(notes=notes)
    for sp in found:
        held_out = set(feature_columns(sp.test, s))
        shared = [c for c in feature_columns(sp.train, s) if c in held_out and c != sp.column
                  and sp.train.columns[c].kind == sp.test.columns[c].kind]
        if not shared or not sp.in_test.any():
            continue
        out.checked += 1
        seen = pd.unique(row_hash(sp.train, shared)[sp.in_train])
        hit = np.isin(row_hash(sp.test, shared), seen) & sp.in_test
        if hit.any():
            n, total = int(hit.sum()), int(sp.in_test.sum())
            chance = chance_pairs(sp.train, shared, total) * sp.in_train.mean()
            out.items.append(Finding(
                sp.place, "", f"held-out rows whose features also appear in train "
                f"({min(chance, total):,.0f} expected by chance)", n / total,
                MEASURED if chance < 0.1 * n else HEURISTIC, n,
                at_rows(sp.test, [], positions(hit), s)))
        near = _almost_in_train(sp, shared) & sp.in_test & ~hit
        if near.any():
            n = int(near.sum())
            out.items.append(Finding(
                sp.place, "", "held-out rows that match a training row in all but one column, or "
                "but for case, spaces and the 5th digit", n / int(sp.in_test.sum()), HEURISTIC, n,
                at_rows(sp.test, [], positions(near), s)))
    return out


def _almost_in_train(sp: Split, shared: list[str]) -> np.ndarray:
    """Held-out rows that meet a training row once one column is left out, wherever that is
    much more than chance would give."""
    near = np.zeros(sp.test.n, dtype=bool)
    vary = [c for c in shared if sp.train.columns[c].distinct > 1]
    if len(vary) < 5:
        return near

    def parts(t: Table) -> dict[str, np.ndarray]:
        return {c: column_hash(t.columns[c], loose=True) * weight(c) for c in vary}

    a = parts(sp.train)
    b = a if sp.test is sp.train else parts(sp.test)
    whole_a, whole_b = (np.sum(list(p.values()), axis=0, dtype="uint64") for p in (a, b))
    for drop in [None, *vary]:
        x, y = (whole_a, whole_b) if drop is None else (whole_a - a[drop], whole_b - b[drop])
        # A hash table of the training rows, asked only about held-out rows not yet matched.
        left = np.flatnonzero(sp.in_test & ~near)
        hit = left[pd.Series(y[left]).isin(x[sp.in_train]).to_numpy()]
        if len(hit):
            chance = chance_pairs(sp.train, [c for c in vary if c != drop], int(sp.in_test.sum()))
            if chance * sp.in_train.mean() < 0.1 * len(hit):
                near[hit] = True
    return near


@measure("split_entities")
def split_entities(tables: Tables, s: Settings) -> Findings:
    found, notes = splits(tables)
    out = Findings(notes=notes)
    for sp in found:
        declared = sp.train.config.entity or sp.test.config.entity
        ids = [c for c in sp.train.columns if is_id_name(c) and c in sp.test.columns
               and c not in sp.train.key and sp.train.columns[c].distinct < sp.train.n]
        for names in [declared] if declared else [[c] for c in ids]:
            out.checked += 1
            train = pd.unique(row_hash(sp.train, names)[sp.in_train])
            side = row_hash(sp.test, names)
            hit = np.isin(side, train) & sp.in_test
            for c in names:
                hit &= sp.test.columns[c].raw.notna().to_numpy()
            if hit.any():
                n, total = int(hit.sum()), int(sp.in_test.sum())
                distinct = len(np.unique(side[hit]))
                out.items.append(Finding(
                    sp.place, " + ".join(names), f"held-out rows whose {' + '.join(names)} is "
                    f"also in train ({distinct:,} distinct)", n / total,
                    MEASURED if declared else HEURISTIC, n,
                    at_rows(sp.test, names, positions(hit), s)))
    return out


@measure("split_time")
def split_time(tables: Tables, s: Settings) -> Findings:
    found, notes = splits(tables)
    out = Findings(notes=notes)
    for sp in found:
        tc = sp.train.time_column
        if not tc or tc != sp.test.time_column:
            continue
        out.checked += 1
        train = sp.train.columns[tc].values[sp.in_train]
        test = sp.test.columns[tc].values
        end = train[train <= pd.Timestamp(s.now)].max()  # one date typed wrong is not the end
        early = (test <= end).to_numpy(dtype=bool) & sp.in_test
        if early.any():
            n, total = int(early.sum()), int(sp.in_test.sum())
            out.items.append(Finding(
                sp.place, tc, f"held-out rows dated on or before the end of train ("
                f"{show(sp.train, tc, end, s)})",
                n / total, HEURISTIC, n, at_rows(sp.test, [tc], positions(early), s)))
    return out
