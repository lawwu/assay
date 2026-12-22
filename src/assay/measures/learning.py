"""What trying to learn the label says about the data: wrong labels, signal, size."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from assay.config import Settings
from assay.gatherers.base import HEURISTIC, MEASURED, Finding, Findings
from assay.gatherers.tables import Table, Tables
from assay.measures.base import at_rows, measure, positions, show
from assay.measures.columns import copies_of_label, is_class
from assay.measures.probe import FOLDS, NoProbe, Probe, fit_predict, losses, probe
from assay.measures.splits import splits


def _probed(tables: Tables, s: Settings, out: Findings):
    """Each labeled table with its probe. Why a table has none goes in the notes."""
    for t in tables:
        if not t.config.label:
            continue
        try:
            p = probe(t, s)
        except NoProbe as e:
            out.notes.append(f"{t.name}: no probe: {e}")
            continue
        out.checked += 1
        yield t, p


# -------------------------------------------------------------------------- labels


@measure("missing_labels")
def missing_labels(tables: Tables, s: Settings) -> Findings:
    out = Findings()
    for t in tables:
        if not (label := t.config.label):
            continue
        out.checked += 1
        gone = t.columns[label].raw.isna().to_numpy()
        if n := int(gone.sum()):
            out.items.append(Finding(t.name, label, "rows without a label", n / t.n, MEASURED, n,
                                     at_rows(t, [], positions(gone), s)))
    return out


def noise_floor(p: Probe) -> tuple[float, float]:
    """The share of labels that look wrong at random, and twice its standard error.

    Sort rows by how sure the probe is and compare its two surest fifths. Where classes merely
    overlap, disagreement with the label fades as the probe grows surer. Labels that are wrong at
    random do not care how clear the row is, so disagreement stops fading. Following the line
    from the second fifth through the first estimates where it stops."""
    wrong = p.out.argmax(axis=1) != p.y
    order = np.argsort(-p.out.max(axis=1), kind="stable")
    first, second = np.array_split(order, 5)[:2]
    a, b, n = wrong[first].mean(), wrong[second].mean(), len(first)
    floor = float(2 * a - b)
    twice = 2 * math.sqrt((4 * a * (1 - a) + b * (1 - b)) / n + 1 / n**2)
    # A probe that is often wrong on its surest rows has no firm ground to estimate from: with
    # subjective scores (wine quality) the line would give 20% "errors" that are just doubt.
    prior = np.bincount(p.y, minlength=p.out.shape[1]) / len(p.y)
    blind = float((1 - prior[p.out[first].argmax(axis=1)]).mean())
    return (floor, twice) if a < 0.4 * blind else (0.0, twice)


def suspects(p: Probe) -> np.ndarray:
    """Rows whose label confident learning (Northcutt et al., 2021) calls wrong and to which the
    probe gives under 10%, most doubtful first. A class counts for a row when its probability
    reaches that class's average among rows so labeled; the likeliest such class wins."""
    own = p.out[np.arange(len(p.y)), p.y]
    usual = np.array([p.out[p.y == k, k].mean() if (p.y == k).any() else 2.0
                      for k in range(p.out.shape[1])])
    counted = np.where(p.out >= usual, p.out, -1.0)
    picked = (counted.max(axis=1) >= 0) & (counted.argmax(axis=1) != p.y) & (own < 0.1)
    return np.flatnonzero(picked)[np.argsort(own[picked], kind="stable")]


def _trimmed_miss(p: Probe) -> np.ndarray:
    """How far each number label is from its prediction, by a probe trained without the worst
    misses. A wildly wrong label drags its neighbors' predictions along, which would hide it."""
    miss = p.y - p.out
    low, high = np.quantile(miss, [0.25, 0.75])
    off = np.abs(miss - np.median(miss))
    keep = off <= max(3 * (high - low), float(np.quantile(off, 0.995)))
    if keep.all():
        return miss
    guess = np.zeros(len(miss))
    for f in range(FOLDS):
        held = p.fold == f
        guess[held] = fit_predict(None, p.x[~held & keep], p.y[~held & keep], p.x[held])[0]
    return p.y - guess


def _apart(miss: np.ndarray, gap: float) -> np.ndarray:
    """The rows whose miss stands apart from every other row's, worst first.

    Looks for a jump in the sorted misses. One row must be `gap` times farther out than the next.
    Several rows beyond one jump need less: where misses thin out like a power law, k of them
    sit beyond a jump of r by chance with odds r^(-2k), and 1 in 100 is asked for here."""
    off = np.abs(miss - np.median(miss))
    low, high = np.quantile(miss, [0.25, 0.75])
    order = np.argsort(-off)
    most = max(1, len(miss) // 100)
    for k in range(min(most, len(miss) - 1), 0, -1):
        need = max(1.3, min(gap, 100 ** (1 / (2 * k))))
        if off[order[k - 1]] > 3 * (high - low) and off[order[k - 1]] >= need * off[order[k]]:
            return order[:k]
    return order[:0]


def _recheck(t: Table, p: Probe, i: int, expected: Any, chance: float | None,
             s: Settings) -> dict[str, Any]:
    own = p.classes[p.y[i]] if p.classes else float(p.y[i])
    return {"table": t.name, "row": int(p.rows[i]) + 1, "label": show(t, p.label, own, s),
            "probe_expects": show(t, p.label, expected, s),
            "probe_gives_label": "" if chance is None else round(chance, 3)}


@measure("label_errors")
def label_errors(tables: Tables, s: Settings) -> Findings:
    out = Findings()
    for t, p in _probed(tables, s, out):
        out.notes += p.notes
        if p.classes is None:
            miss = _trimmed_miss(p)
            rows = _apart(miss, s.limits["outlier_gap"])
            if len(rows):
                text = "; ".join(f"row {p.rows[i] + 1}: {show(t, p.label, float(p.y[i]), s)}, "
                                 f"probe expects {show(t, p.label, float(p.y[i] - miss[i]), s)}"
                                 for i in rows[:5])
                out.recheck += [_recheck(t, p, i, float(p.y[i] - miss[i]), None, s) for i in rows]
                out.items.append(Finding(t.name, p.label, "answers standing far from what the "
                                         "other columns suggest", len(rows) / len(miss),
                                         HEURISTIC, len(rows), text))
            continue
        floor, twice = noise_floor(p)
        rows = suspects(p)
        text = "; ".join(
            f"row {p.rows[i] + 1}: labeled {show(t, p.label, p.classes[p.y[i]], s)}, looks like "
            f"{show(t, p.label, p.classes[p.out[i].argmax()], s)}" for i in rows[:5])
        if floor - twice > 0:
            out.recheck += [_recheck(t, p, i, p.classes[p.out[i].argmax()],
                                     float(p.out[i, p.y[i]]), s) for i in rows]
            out.items.append(Finding(
                t.name, p.label, f"about {floor:.1%} of labels look wrong at random (give or take "
                f"{twice:.1%}); {len(rows):,} rows to check first", floor, HEURISTIC, len(rows),
                text))
        else:
            out.notes.append(
                f"{t.name}: no sign of labels wrong at random, though fewer than about "
                f"{max(floor, 0) + twice:.1%} would not show in a table like this one, nor any "
                "where the columns say little about the label."
                + (f" The most doubtful rows: {text}" if text else ""))
    return out


# ------------------------------------------------------------------ signal and size


def headline(p: Probe) -> str:
    text = (f"the {'remaining' if p.suspect else 'other'} columns explain {max(p.skill, 0):.0%} "
            f"of {p.label}")
    if p.classes is not None:
        right = float((p.out.argmax(axis=1) == p.y).mean())
        most = float(np.bincount(p.y).max() / len(p.y))
        text += f"; the probe is right {right:.0%} of the time, always guessing one class {most:.0%}"
    return text


@measure("signal")
def signal(tables: Tables, s: Settings) -> Findings:
    out = Findings()
    for t, p in _probed(tables, s, out):
        out.notes += p.notes
        each = p.fold_skills
        low = each.mean() - 2 * each.std(ddof=1) / math.sqrt(FOLDS)
        if low <= 0.005:
            out.items.append(Finding(
                t.name, p.label, "the other columns do not predict it: a probe does no better "
                f"than guessing (explains {p.skill:.1%})", 1.0, HEURISTIC))
        else:
            out.summary = headline(p)
            out.notes.append(f"{t.name}: {headline(p)}")
    return out


@measure("enough_rows")
def enough_rows(tables: Tables, s: Settings) -> Findings:
    """Does the probe still improve when its training rows double?"""
    out = Findings()
    for t, p in _probed(tables, s, out):
        if p.skill < 0.01:
            out.notes.append(f"{t.name}: nothing learned, so no learning curve")
            continue
        half = np.random.default_rng(1).random(len(p.y)) < 0.5
        k = None if p.classes is None else len(p.classes)
        less = np.zeros(len(p.y))
        for f in range(FOLDS):
            held, train = p.fold == f, (p.fold != f) & half
            guess, _ = fit_predict(k, p.x[train], p.y[train], p.x[held])
            less[held] = losses(p.y[held], guess)
        gain = (less - p.loss) / p.base.mean()
        mean, twice = float(gain.mean()), 2 * float(gain.std()) / math.sqrt(len(gain))
        n = int(len(p.y) * (1 - 1 / FOLDS))
        curve = (f"going from {n // 2:,} to {n:,} training rows lifts what is explained from "
                 f"{max(p.skill - mean, 0):.0%} to {p.skill:.0%}")
        out.notes.append(f"{t.name}: {curve}")
        if p.sampled:
            out.notes.append(f"{t.name}: the probe saw a sample, so this is not held against the "
                             "data")
        elif mean - twice > 0:
            out.items.append(Finding(t.name, p.label, f"still learning: {curve}", mean, HEURISTIC))
    return out


@measure("test_size")
def test_size(tables: Tables, s: Settings) -> Findings:
    """How far off a held-out score could be by luck: for classes, recall on the rarest one."""
    found, notes = splits(tables)
    out = Findings(notes=notes)
    for sp in found:
        label = sp.test.config.label or sp.train.config.label
        if not label or label not in sp.test.columns:
            continue
        c = sp.test.columns[label]
        held = c.raw[sp.in_test].dropna()
        if held.empty:
            continue
        if is_class(c):
            counts = held.value_counts()
            n, who = int(counts.iloc[-1]), show(sp.test, label, counts.index[-1], s)
            margin = min(0.98 / math.sqrt(n), 0.5)  # 1.96 * sqrt(0.5 * 0.5 / n)
            what = (f"{n:,} held-out rows of class {who}: its measured recall could be off by "
                    f"{margin * 100:.0f} points either way")
        elif c.kind == "numeric":
            n = len(held)
            margin = min(1.96 / math.sqrt(2 * n), 0.5)  # of a root mean squared error
            what = f"{n:,} held-out rows: a measured error could be off by {margin:.0%} either way"
        else:
            continue
        out.checked += 1
        out.items.append(Finding(sp.place, label, what, margin, MEASURED, n))
    return out


@measure("weak_groups")
def weak_groups(tables: Tables, s: Settings) -> Findings:
    """Groups the probe learns under half as much about, allowing for each group's own mix."""
    out = Findings()
    for t in tables:
        if not t.config.label:
            continue
        copies = {name for name, _, _ in copies_of_label(t, s)}
        names = t.config.groups or [
            c.name for c in t.columns.values()
            if (c.kind in {"category", "boolean"} or c.whole) and 2 <= c.distinct <= 12 and c.name not in {t.config.label, t.config.split, *copies}]
        try:
            p = probe(t, s)
        except NoProbe as e:
            out.notes.append(f"{t.name}: no probe: {e}")
            continue
        if not names or p.skill < 0.05:
            out.notes.append(f"{t.name}: " + ("too little learned to compare groups" if names
                                              else "no column with 2 to 12 categories"))
            continue
        for name in names:
            out.checked += 1
            raw = t.columns[name].raw.iloc[p.rows]
            for value, where in raw.groupby(raw.to_numpy()).indices.items():
                if len(where) < 100:
                    continue
                y = p.y[where]
                if p.classes is None:
                    own = float(y.var())
                else:
                    mix = np.bincount(y) / len(y)
                    own = float(-(mix[mix > 0] * np.log(mix[mix > 0])).sum())
                if own <= 0:
                    continue
                loss = p.loss[where] / own
                skill = float(1 - loss.mean())
                if skill + 3 * loss.std() / math.sqrt(len(loss)) < 0.5 * p.skill:
                    out.items.append(Finding(
                        t.name, name, f"for {show(t, name, value, s)} the other columns explain "
                        f"{max(skill, 0):.0%} of the label, against {p.skill:.0%} overall",
                        len(where) / len(p.y), HEURISTIC, len(where)))
    return out


