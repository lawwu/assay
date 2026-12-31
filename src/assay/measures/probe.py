"""The probe: a small model used as a measuring instrument, never as a result.

Some questions about a dataset can only be answered by trying to learn from it: is there
anything to learn, would more rows help, which labels does everything else in the data argue
against. assay fits extremely randomized trees (scikit-learn's) with 5-fold cross-validation
and keeps the out-of-fold predictions, so every row is judged by a model that never saw it.
Boosted trees scored about the same in trials and took several times longer on many classes.

Rows with identical features, and rows of one declared entity, always share a fold. Otherwise
a repeated row would be judged by its own twin.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from assay.config import Settings
from assay.gatherers.tables import Table
from assay.measures.columns import is_class
from assay.measures.hashing import row_hash
from assay.measures.leaks import probe_leaves_out
from assay.measures.rows import feature_columns

FOLDS = 5
MIN_ROWS = 200  # fewer labeled rows than this and the answers would be noise
MIN_CLASS_ROWS = 10  # smaller classes are left out of the probe (class-balance reports them)
MAX_CLASSES = 50
MAX_LEVELS = 250  # rarer categories than the first 250 are pooled
TREES = 200


class NoProbe(Exception):
    """Why this table cannot be probed."""


@dataclass
class Probe:
    label: str
    classes: list | None  # the label's values, or None when the label is a number
    features: list[str]
    suspect: list[str]  # columns left out because they seem to give the label away
    rows: np.ndarray  # positions in the table of the rows looked at
    fold: np.ndarray
    x: np.ndarray
    y: np.ndarray  # class codes, or numbers
    out: np.ndarray  # out-of-fold: a probability per class, or a predicted number
    loss: np.ndarray  # per row, out of fold
    base: np.ndarray  # the same for always guessing the training folds' average
    labeled: int  # rows with a label, before sampling
    notes: list[str] = field(default_factory=list)

    @property
    def skill(self) -> float:
        """The share of the label's uncertainty (log loss, or squared error) explained."""
        return float(1 - self.loss.mean() / self.base.mean())

    @property
    def fold_skills(self) -> np.ndarray:
        return np.array([1 - self.loss[self.fold == k].mean() / self.base[self.fold == k].mean()
                         for k in range(FOLDS)])

    @property
    def sampled(self) -> bool:
        return len(self.rows) < self.labeled


def encode(parts: list[tuple[Table, np.ndarray]], columns: list[str]) -> np.ndarray:
    """Rows of one table, or of two with the same columns, as numbers. Dates become days, and
    categories codes from common to rare. Missing stays missing, which the learner treats as a
    value of its own."""
    out = []
    for name in columns:
        kind = parts[0][0].columns[name].kind
        if kind in {"category", "boolean"}:
            raw = pd.concat([t.columns[name].raw.iloc[r] for t, r in parts], ignore_index=True)
            codes, _ = pd.factorize(raw)
            order = np.argsort(-np.bincount(codes[codes >= 0], minlength=1), kind="stable")
            rank = np.empty(len(order))
            rank[order] = np.arange(len(order))
            v = np.where(codes < 0, np.nan, np.minimum(rank[codes], MAX_LEVELS))
        else:
            v = pd.concat([t.columns[name].values.iloc[r] for t, r in parts], ignore_index=True)
            if kind == "datetime":
                v = (v - pd.Timestamp(0)) / pd.Timedelta(days=1)
            v = v.to_numpy(dtype="float64", na_value=np.nan)
            v = np.where(np.isfinite(v), v, np.nan)
        out.append(v)
    return np.column_stack(out)


def folds(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A fold for each row, whole groups together. With hardly any distinct groups (a few
    coarse columns), rows are dealt out one by one instead."""
    codes, uniques = pd.factorize(groups)
    if len(uniques) < 50:
        return rng.permutation(len(groups)) % FOLDS
    return (rng.permutation(len(uniques)) % FOLDS)[codes]


def fit_predict(classes: int | None, x: np.ndarray, y: np.ndarray,
                new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Train on (x, y); return predictions for `new` and the no-model guess for it."""
    # Imported here because it takes about 2 s, and data without a label or a split never needs it.
    from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

    params: dict[str, Any] = {"n_estimators": TREES, "min_samples_leaf": 3, "max_features": 0.5,
                              "random_state": 0, "n_jobs": max(1, (os.cpu_count() or 2) // 2)}
    if classes is None:
        model = ExtraTreesRegressor(**params).fit(x, y)
        return model.predict(new), np.full(len(new), y.mean())
    count = np.bincount(y, minlength=classes)
    prior = np.tile((count + 0.5) / (count + 0.5).sum(), (len(new), 1))
    model = ExtraTreesClassifier(**params).fit(x, y)
    p = np.zeros((len(new), classes))
    p[:, model.classes_] = model.predict_proba(new)
    # 200 trees agreeing is strong evidence, not certainty.
    return (p * TREES + prior) / (TREES + 1), prior


def losses(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    if p.ndim == 1:
        return (y - p) ** 2
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-6, 1))


def build(t: Table, s: Settings) -> Probe:
    label = t.config.label
    if not label:
        raise NoProbe("no label")
    c = t.columns[label]
    known = np.flatnonzero(c.raw.notna().to_numpy())
    classes = None
    if is_class(c):
        counts = c.raw.value_counts()
        kept = counts.index[counts >= MIN_CLASS_ROWS]
        if len(kept) < 2:
            raise NoProbe(f"{label} has fewer than 2 classes with {MIN_CLASS_ROWS} rows")
        if len(kept) > MAX_CLASSES:
            raise NoProbe(f"{label} has {len(kept)} classes; the probe stops at {MAX_CLASSES}")
        classes = sorted(kept.tolist(), key=str)
        known = known[c.raw.iloc[known].isin(kept).to_numpy()]
    elif c.kind == "numeric":
        known = known[np.isfinite(c.values.iloc[known].to_numpy(dtype=float))]
    else:
        raise NoProbe(f"{label} holds {c.kind}, not classes or numbers")
    if len(known) < MIN_ROWS:
        raise NoProbe(f"{len(known)} labeled rows; the probe needs {MIN_ROWS}")
    suspect = probe_leaves_out(t, s)
    usable = [f for f in feature_columns(t, s) if f not in suspect]
    features = [f for f in usable if t.columns[f].kind != "text"]
    text = [f for f in usable if f not in features]
    if not features:
        raise NoProbe("no number, date or category column to learn from")
    rng = np.random.default_rng(0)
    cap = int(s.limits["probe_rows"])
    rows = known if len(known) <= cap else np.sort(rng.choice(known, cap, replace=False))
    x = encode([(t, rows)], features)
    if classes is None:
        y = c.values.iloc[rows].to_numpy(dtype=float)
    else:
        y = pd.Categorical(c.raw.iloc[rows], categories=classes).codes.astype(int)
    fold = folds(row_hash(t, t.config.entity or features)[rows], rng)
    k = None if classes is None else len(classes)
    out = np.zeros(len(rows) if k is None else (len(rows), k))
    base = np.zeros_like(out)
    for f in range(FOLDS):
        held = fold == f
        out[held], base[held] = fit_predict(k, x[~held], y[~held], x[held])
    p = Probe(label, classes, features, suspect, rows, fold, x,
              y, out, losses(y, out), losses(y, base), len(known))
    p.notes.append(
        f"{t.name}: 5-fold probe on {len(features)} columns and "
        + (f"a random {len(rows):,} of {len(known):,} labeled rows" if p.sampled
           else f"{len(rows):,} labeled rows")
        + (f"; left out as possible leaks: {', '.join(suspect)}" if suspect else "")
        + (f"; free text left out: {', '.join(text)}" if text else ""))
    return p


def probe(t: Table, s: Settings) -> Probe:
    """The table's probe, fitted once and shared by every check that needs it."""
    if "probe" not in t.cache:
        try:
            t.cache["probe"] = build(t, s)
        except NoProbe as e:
            t.cache["probe"] = e
    got = t.cache["probe"]
    if isinstance(got, NoProbe):
        raise got
    return got
