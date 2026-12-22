"""Measurements that look at one column at a time (or at pairs of columns in one table)."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from assay.config import Settings
from assay.gatherers.base import HEURISTIC, MEASURED, Finding, Findings
from assay.gatherers.tables import Column, Table, Tables, date_parts, is_id_name, words
from assay.measures.base import at_rows, measure, positions, show

# ------------------------------------------------------------------ completeness


@measure("missing")
def missing(tables: Tables, s: Settings) -> Findings:
    out = Findings()
    for t in tables:
        for c in t.columns.values():
            out.checked += 1
            if c.missing:
                n = round(c.missing * t.n)
                what = "every value is missing" if c.kind == "empty" else "missing values"
                out.items.append(Finding(t.name, c.name, what, c.missing, rows=n,
                                         examples=at_rows(t, [], positions(c.raw.isna()), s)))
    return out


PLACEHOLDERS = {"", "?", "-", "--", "---", ".", "n/a", "na", "n.a.", "none", "null", "nil", "nan",
                "#n/a", "#ref!", "missing", "unknown", "undefined", "tbd", "not available",
                "not provided", "no data", "xxx"}
SENTINELS = [-1, -9, -99, -999, -9999, -99999, 99, 999, 9999, 99999, 999999]
PLACEHOLDER_DATES = pd.DatetimeIndex(np.array(
    ["1900-01-01", "1970-01-01", "1899-12-30", "2099-12-31", "9999-12-31"],
    dtype="datetime64[us]"))


def _sentinels(c: Column) -> list[tuple[float, str]]:
    """Repeated codes like -999 that sit apart from the rest of the column."""
    v = c.values.dropna().to_numpy(dtype=float)
    out = []
    floor = max(3, 0.001 * len(v))
    for code in SENTINELS:
        n = int((v == code).sum())
        rest = v[v != code]
        if n < floor or len(rest) == 0:
            continue
        lo, hi = rest.min(), rest.max()
        gap = lo - code if code < lo else code - hi
        only_negative = code < 0 <= lo
        # One step below a scale that starts at 0 is normal for -1 on small scales (-1, 0, 1).
        if only_negative and hi > 2:
            out.append((float(code), "the only negative value, and it repeats"))
        elif gap > max(hi - lo, 1):
            out.append((float(code), "repeats, far outside every other value"))
    return out


@measure("hidden_missing")
def hidden_missing(tables: Tables, s: Settings) -> Findings:
    out = Findings()
    for t in tables:
        for c in t.columns.values():
            if c.kind == "empty":
                continue
            out.checked += 1
            found: list[tuple[pd.Series, str]] = []
            raw = c.stray if c.stray is not None else c.raw if c.kind in {"category", "text"} \
                else None
            if raw is not None and len(raw):
                present = raw.dropna()
                counts = present.value_counts()
                hits = [v for v in counts.index if str(v).strip().casefold() in PLACEHOLDERS]
                if hits:
                    names = ", ".join(show(t, c.name, str(v), s) for v in hits[:4])
                    found.append((present.isin(hits), f"{names} used as a value"))
            if c.kind == "numeric" and c.name not in t.key:
                for code, why in _sentinels(c):
                    found.append((c.values == code, f"{show(t, c.name, code, s)} {why}"))
            if c.kind == "datetime":
                hit = c.values.isin(PLACEHOLDER_DATES)
                if hit.sum() >= 3:
                    found.append((hit, "a default date such as 1970-01-01, repeated"))
            for mask, what in found:
                where = mask.index[mask.to_numpy(dtype=bool)].to_numpy()
                out.items.append(Finding(t.name, c.name, what, len(where) / t.n, HEURISTIC,
                                         len(where), at_rows(t, [c.name], where, s)))
    return out


# ------------------------------------------------------------------- consistency


def _one_edit(a: str, b: str) -> bool:
    """One letter added, dropped, changed or swapped. Values with digits are codes (737-3A4 and
    737-3H4 are two aircraft), so they never count."""
    if abs(len(a) - len(b)) > 1 or any(ch.isdigit() for ch in a + b):
        return False
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    return (a[i + 1:] == b[i + 1:] or a[i + 1:] == b[i:] or a[i:] == b[i + 1:]
            or (a[i:i + 2] == b[i:i + 2][::-1] and a[i + 2:] == b[i + 2:]))


@measure("variants")
def variants(tables: Tables, s: Settings) -> Findings:
    out = Findings()
    for t in tables:
        for c in t.columns.values():
            if c.kind != "category" or c.name in t.personal:
                continue
            out.checked += 1
            counts = c.raw.value_counts()
            plain = pd.Series([re.sub(r"[\s_\-./]+", " ", str(v)).strip().casefold()
                               for v in counts.index], index=counts.index)
            minor, pairs = [], []
            for _, group in counts.groupby(plain.to_numpy(), sort=False):
                if len(group) > 1:
                    minor += list(group.index[1:])
                    pairs.append(" / ".join(f"{show(t, c.name, v, s)} ×{n:,}"
                                            for v, n in group.items()))
            if minor:
                where = positions(c.raw.isin(minor))
                out.items.append(Finding(
                    t.name, c.name, "one value spelled several ways (case, spaces or "
                    "punctuation)", len(where) / t.n, HEURISTIC, len(where),
                    "; ".join(pairs[:3])))
            # Likely typos: rare, and one letter from a value at least 20 times as common.
            merged = counts.groupby(plain.to_numpy()).sum().sort_values(ascending=False)
            if len(merged) > 500:
                continue
            typos, pairs = [], []
            for rare, n in merged.items():
                if len(str(rare)) < 5:
                    continue
                twin = next((v for v, m in merged.items()
                             if m >= 20 * n and _one_edit(str(rare), str(v))), None)
                if twin is not None:
                    typos.append(rare)
                    pairs.append(f"{show(t, c.name, str(rare), s)} ×{n:,} beside "
                                 f"{show(t, c.name, str(twin), s)} ×{merged[twin]:,}")
            if typos:
                raw = plain.index[plain.isin(typos)]
                where = positions(c.raw.isin(raw))
                out.items.append(Finding(t.name, c.name, "rare values one letter from a common "
                                         "one", len(where) / t.n, HEURISTIC, len(where),
                                         "; ".join(pairs[:3])))
    return out


@measure("mixed_types")
def mixed_types(tables: Tables, s: Settings) -> Findings:
    out = Findings()
    kinds: dict[str, dict[str, str]] = {}
    for t in tables:
        for c in t.columns.values():
            if c.kind == "empty":
                continue
            out.checked += 1
            if is_id_name(c.name):
                kinds.setdefault(c.name, {})[t.name] = \
                    "number" if c.kind == "numeric" else "text"
            if c.stray is not None:
                bad = c.stray[~c.stray.str.strip().str.casefold().isin(PLACEHOLDERS)]
                if len(bad):
                    noun = "number" if c.kind == "numeric" else "date"
                    out.items.append(Finding(
                        t.name, c.name, f"text in a {noun} column", len(bad) / t.n, MEASURED,
                        len(bad), at_rows(t, [c.name], bad.index.to_numpy(), s)))
            if c.formats is not None:
                _date_formats(t, c, out, s)
    for name, by_table in kinds.items():
        if len(set(by_table.values())) > 1:
            where = ", ".join(f"{k} in {t}" for t, k in by_table.items())
            out.items.append(Finding(next(iter(by_table)), name, f"stored as {where}", 1.0))
    return out


def _date_formats(t: Table, c: Column, out: Findings, s: Settings) -> None:
    assert c.formats is not None
    family = c.formats.str.replace("YYYY-MM-DD hh:mm", "YYYY-MM-DD")
    counts = family.value_counts()
    if len(counts) > 1:
        where = positions(family.notna() & (family != counts.index[0]))
        out.items.append(Finding(
            t.name, c.name, "dates in more than one format: "
            + ", ".join(f"{f} ×{n:,}" for f, n in counts.items()),
            len(where) / t.n, MEASURED, len(where), at_rows(t, [c.name], where, s)))
    slashed = c.raw[family.fillna("").str.startswith("a").astype(bool)]
    if len(slashed):
        first, second = date_parts(slashed.str.strip())
        if (first > 12).any() and (second > 12).any():
            fewer = first > 12 if (first > 12).sum() <= (second > 12).sum() else second > 12
            where = slashed.index[fewer].to_numpy()
            out.items.append(Finding(
                t.name, c.name, "day-first and month-first dates in one column, so dates up to "
                "the 12th are ambiguous", len(where) / t.n, MEASURED, len(where),
                at_rows(t, [c.name], where, s)))


# -------------------------------------------------------------------- timeliness


@measure("freshness")
def freshness(tables: Tables, s: Settings) -> Findings:
    """Only tables with a max_age_days are checked; for the rest the newest row is a note."""
    out = Findings()
    for t in tables:
        if not t.time_column:
            continue
        v = t.columns[t.time_column].values
        past = v[v <= pd.Timestamp(s.now)]
        if past.empty:
            continue
        newest = past.max()
        age = (pd.Timestamp(s.now) - newest).days
        text = f"newest {t.time_column} is {show(t, t.time_column, newest, s)}, {age:,} days ago"
        limit = t.config.max_age_days
        if limit is None:
            out.notes.append(f"{t.name}: {text}")
            continue
        out.checked += 1
        if age > limit:
            out.items.append(Finding(t.name, t.time_column, f"{text}; the limit is {limit:g}",
                                     1.0))
    return out


FUTURE_OK = {"due", "expiry", "expires", "expiration", "end", "until", "scheduled", "planned",
             "deadline", "renewal", "valid", "next", "maturity", "forecast", "target"}


@measure("future")
def future(tables: Tables, s: Settings) -> Findings:
    out = Findings()
    horizon = pd.Timestamp(s.now) + pd.Timedelta(days=1)  # a day of slack for time zones
    for t in tables:
        for c in t.columns.values():
            if c.kind != "datetime" or FUTURE_OK & set(words(c.name)):
                continue
            out.checked += 1
            late = (c.values > horizon) & ~c.values.isin(PLACEHOLDER_DATES)
            if late.any():
                where = positions(late)
                basis = MEASURED if c.name == t.config.time_column else HEURISTIC
                out.items.append(Finding(t.name, c.name, "dates in the future", len(where) / t.n,
                                         basis, len(where), at_rows(t, [c.name], where, s)))
    return out


@measure("time_gaps")
def time_gaps(tables: Tables, s: Settings) -> Findings:
    """Days with no rows, in tables whose rows otherwise come nearly every day (or weekday)."""
    out = Findings()
    for t in tables:
        if not t.time_column:
            continue
        v = t.columns[t.time_column].values.dropna()
        v = v[(v <= pd.Timestamp(s.now)) & ~v.isin(PLACEHOLDER_DATES)]
        days = pd.DatetimeIndex(np.sort(v.dt.normalize().unique()))
        if len(days) < 30:
            continue
        # A few stray old dates must not stretch the calendar.
        lo, hi = v.quantile(0.001).normalize(), v.quantile(0.999).normalize()
        days = days[(days >= lo) & (days <= hi)]
        freq = "B" if (days.day_of_week >= 5).mean() < 0.01 else "D"
        expected = pd.date_range(lo, hi, freq=freq)
        gone = expected.difference(days)
        share = len(gone) / max(len(expected), 1)
        if share > 0.2:
            continue  # rows do not come daily, so an empty day means nothing
        # Days are only expected to have rows if a typical day has several.
        if len(v) / len(expected) < 5:
            continue
        out.checked += 1
        if len(gone):
            run = (gone.to_series().diff() != pd.Timedelta(days=1)).cumsum()
            spans = [f"{g.iloc[0].date()}" + (f" to {g.iloc[-1].date()}" if len(g) > 1 else "")
                     for _, g in gone.to_series().groupby(run)]
            what = f"{len(gone)} {'weekday' if freq == 'B' else 'day'}(s) with no rows"
            more = f"; and {len(spans) - 3} more" if len(spans) > 3 else ""
            out.items.append(Finding(t.name, t.time_column, what, share, HEURISTIC,
                                     examples="; ".join(spans[:3]) + more))
    return out


# ---------------------------------------------------------------------- validity

NON_NEGATIVE = {"quantity", "qty", "count", "price", "distance", "duration", "height", "weight",
                "width", "length", "area", "population", "mileage", "size", "seats"}
CHANGE = {"change", "delta", "diff", "difference", "growth", "return", "net", "adjustment",
          "log", "zscore", "scaled", "normalized"}


def name_range(name: str) -> tuple[float, float, str] | None:
    """What a column's name says its limits are, if anything."""
    w = words(name)
    if not w or CHANGE & set(w):
        return None
    last = w[-1]
    if last == "age" or w[0] == "age" and len(w) == 1:
        return 0, 120, "an age"
    if last in {"lat", "latitude"}:
        return -90, 90, "a latitude"
    if last in {"lon", "lng", "long", "longitude"}:
        return -180, 180, "a longitude"
    if {"pct", "percent", "percentage"} & set(w):
        return 0, 100, "a percentage"
    if last in {"prob", "probability"}:
        return 0, 1, "a probability"
    exact = {"month": (1, 12), "day": (1, 31), "hour": (0, 24), "minute": (0, 59),
             "weekday": (0, 7)}
    if len(w) == 1 and last in exact:
        return *exact[last], f"a {last}"
    if NON_NEGATIVE & {last, last.rstrip("s")} or w[0] in {"num", "n"}:
        return 0, np.inf, "a quantity"
    return None


@measure("impossible")
def impossible(tables: Tables, s: Settings) -> Findings:
    out = Findings()

    def add(t: Table, c: Column, mask: pd.Series, what: str, basis: str) -> None:
        if mask.any():
            where = positions(mask)
            out.items.append(Finding(t.name, c.name, what, len(where) / t.n, basis, len(where),
                                     at_rows(t, [c.name], where, s)))

    for t in tables:
        for c in t.columns.values():
            allowed = t.config.allowed.get(c.name)
            if allowed is not None:
                out.checked += 1
                bad = c.raw.notna() & ~c.raw.isin(allowed)
                add(t, c, bad, f"not one of the {len(allowed)} allowed values", MEASURED)
            if c.kind not in {"numeric", "datetime"}:
                continue
            if allowed is None:
                out.checked += 1
            v = c.values
            if c.name in t.config.ranges:
                lo, hi = t.config.ranges[c.name]
                bad = pd.Series(False, index=v.index)
                if lo != "":
                    bad |= v < (pd.Timestamp(lo) if c.kind == "datetime" else lo)
                if hi != "":
                    bad |= v > (pd.Timestamp(hi) if c.kind == "datetime" else hi)
                add(t, c, bad, f"outside the declared range {lo} to {hi}", MEASURED)
            elif c.kind == "numeric" and (limits := name_range(c.name)):
                lo, hi, noun = limits
                codes = [code for code, _ in _sentinels(c)]  # already reported as missing
                bad = ((v < lo) | (v > hi)) & ~v.isin(codes) & ~np.isinf(v)
                span = f"below {lo:g}" if hi == np.inf else f"outside {lo:g} to {hi:g}"
                add(t, c, bad, f"{span} for what the name says is {noun}", HEURISTIC)
            if c.kind == "numeric":
                add(t, c, pd.Series(np.isinf(v.to_numpy(dtype=float, na_value=np.nan)),
                                    index=v.index), "infinite values", MEASURED)
    return out


def far_out(v: np.ndarray, gap: float) -> tuple[float, float] | None:
    """The limits beyond which values stand alone, or None.

    A value stands alone when it is more than 3 interquartile ranges outside the middle half
    and at least `gap` times as far from the median as the next value in. The second rule is
    what keeps a long but unbroken tail (incomes, delays) from being called outliers."""
    v = np.sort(v)
    q1, mid, q3 = np.quantile(v, [0.25, 0.5, 0.75])
    iqr = q3 - q1
    if iqr == 0:
        return None
    lo, hi = -np.inf, np.inf
    fence_lo, fence_hi = q1 - 3 * iqr, q3 + 3 * iqr
    high = v[v > fence_hi]
    if len(high):
        inner = v[v <= fence_hi][-1]
        d = np.concatenate([[max(inner - mid, iqr)], high - mid])
        jump = np.flatnonzero(d[1:] >= gap * d[:-1])
        if len(jump):
            hi = float(high[jump[0]])
    low = v[v < fence_lo][::-1]
    if len(low):
        inner = v[v >= fence_lo][0]
        d = np.concatenate([[max(mid - inner, iqr)], mid - low])
        jump = np.flatnonzero(d[1:] >= gap * d[:-1])
        if len(jump):
            lo = float(low[jump[0]])
    return None if (lo, hi) == (-np.inf, np.inf) else (lo, hi)


@measure("outliers")
def outliers(tables: Tables, s: Settings) -> Findings:
    out = Findings()
    for t in tables:
        for c in t.columns.values():
            if c.kind != "numeric" or c.distinct <= 20 or is_id_name(c.name) \
                    or c.name in t.key or c.name in t.config.ranges:
                continue
            v = c.values
            known = v.isin([code for code, _ in _sentinels(c)])
            if limits := name_range(c.name):
                known |= (v < limits[0]) | (v > limits[1])  # already reported as impossible
            kept = v[~known].dropna().to_numpy(dtype=float)
            kept = kept[np.isfinite(kept)]
            if len(kept) < 50:
                continue
            out.checked += 1
            limits = far_out(kept, s.limits["outlier_gap"])
            if limits is None:
                continue
            bad = ((v <= limits[0]) | (v >= limits[1])) & ~known & ~np.isinf(v)
            share = float(bad.mean())
            if share > 0.01:
                continue  # that many is a second group, not a slip
            where = positions(bad)
            mid = show(t, c.name, float(np.median(kept)), s)
            out.items.append(Finding(t.name, c.name, f"values standing alone, far from the "
                                     f"median of {mid}", share, HEURISTIC, len(where),
                                     at_rows(t, [c.name], where, s)))
    return out


# ----------------------------------------------------------- columns that add nothing


@measure("constant")
def constant(tables: Tables, s: Settings) -> Findings:
    out = Findings()
    for t in tables:
        for c in t.columns.values():
            if c.kind == "empty" or t.n < 2:
                continue
            out.checked += 1
            if c.distinct == 1 and c.missing == 0:
                only = show(t, c.name, c.raw.iloc[0], s)
                out.items.append(Finding(t.name, c.name, "one value in every row", 1.0,
                                         examples=only))
            elif c.distinct <= 50 and t.n >= 1000:
                counts = c.raw.value_counts()
                if counts.iloc[0] >= 0.999 * t.n:
                    out.items.append(Finding(
                        t.name, c.name, "one value in at least 99.9% of rows",
                        float(counts.iloc[0] / t.n), HEURISTIC,
                        examples=f"{show(t, c.name, counts.index[0], s)} ×{counts.iloc[0]:,}"))
    return out


def same_fact(t: Table, s: Settings) -> list[tuple[str, str, str, str]]:
    """Pairs of columns that carry one fact: (a, b, how, basis)."""
    if "same_fact" not in t.cache:
        t.cache["same_fact"] = _same_fact(t, s)
    return t.cache["same_fact"]


def _same_fact(t: Table, s: Settings) -> list[tuple[str, str, str, str]]:
    cols = [c for c in t.columns.values() if c.distinct > 1]
    pairs: dict[tuple[str, str], tuple[str, str]] = {}
    codes: dict[str, np.ndarray] = {}

    def code(c: Column) -> np.ndarray:
        if c.name not in codes:
            codes[c.name] = pd.factorize(c.raw)[0]
        return codes[c.name]

    # Equal or one-to-one: both have as many distinct values as the pair does together.
    by_count: dict[tuple[int, float], list[Column]] = {}
    for c in cols:
        by_count.setdefault((c.distinct, c.missing), []).append(c)
    for (distinct, _), group in by_count.items():
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                if a.kind == b.kind and a.raw.equals(b.raw):
                    pairs[a.name, b.name] = "identical in every row", MEASURED
                # factorize numbers values by first appearance, so a one-to-one pair gives the
                # very same codes.
                elif distinct <= 0.5 * t.n and np.array_equal(code(a), code(b)):
                    pairs[a.name, b.name] = ("one-to-one: each value of one goes with one value "
                                             "of the other"), HEURISTIC
    # Correlated numbers, on a sample.
    num = [c for c in cols if c.kind == "numeric" and c.distinct > 10][:200]
    if len(num) > 1 and t.n >= 20:
        frame = pd.DataFrame({c.name: c.values for c in num})
        if len(frame) > s.sample_rows:
            frame = frame.sample(s.sample_rows, random_state=0)
        ranks = frame.replace([np.inf, -np.inf], np.nan)
        r = ranks.corr(min_periods=20).to_numpy()
        for i, j in zip(*np.nonzero(np.triu(np.abs(r) >= s.limits["same_correlation"], 1)),
                        strict=True):
            pair = num[i].name, num[j].name
            pairs.setdefault(pair, (f"correlation {r[i, j]:.4f}", HEURISTIC))
    return [(a, b, how, basis) for (a, b), (how, basis) in pairs.items()]


def copies_of_label(t: Table, s: Settings) -> list[tuple[str, str, str]]:
    """Columns that give the label away: (column, how, basis). Matching the label one-to-one in
    every row is a fact, not a guess; only a high correlation needs judging."""
    label = t.config.label
    return [(b if a == label else a, how, HEURISTIC if how.startswith("corr") else MEASURED)
            for a, b, how, _ in same_fact(t, s) if label and label in (a, b)]


@measure("redundant")
def redundant(tables: Tables, s: Settings) -> Findings:
    out = Findings()
    for t in tables:
        out.checked += len(t.columns)
        if t.n > s.sample_rows:
            out.notes.append(f"{t.name}: correlations on a random {s.sample_rows:,} of "
                             f"{t.n:,} rows")
        for a, b, how, basis in same_fact(t, s):
            if t.config.label in (a, b):
                continue  # that is label-copies
            out.items.append(Finding(t.name, f"{a} + {b}", how, 1.0, basis))
    return out


def label_mix(t: Table, s: Settings) -> list[str]:
    """Number columns whose weighted sum is the label, as casual + registered = total."""
    if not t.config.label:
        return []
    if "label_mix" not in t.cache:
        t.cache["label_mix"] = _exact_mix(t, s)
    return t.cache["label_mix"]


def _exact_mix(t: Table, s: Settings) -> list[str]:
    label = t.columns[t.config.label or ""]
    copies = {name for name, _, _ in copies_of_label(t, s)}
    names = [c.name for c in t.columns.values() if c.kind == "numeric" and c.distinct > 1
             and c is not label and c.name not in copies][:100]
    if label.kind != "numeric" or label.distinct <= 20 or len(names) < 2:
        return []
    frame = pd.DataFrame({c: t.columns[c].values for c in [*names, label.name]}).astype(float)
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    if len(frame) < 10 * len(names):
        return []
    frame = frame.sample(min(len(frame), 20_000), random_state=0)
    z = (frame - frame.mean()) / frame.std().replace(0, 1)
    x, y = z[names].to_numpy(), z[label.name].to_numpy()
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    if ((y - x @ beta) ** 2).mean() > 1e-8:
        return []
    return [n for n, b in zip(names, beta, strict=True) if abs(b) > 1e-3][:6]


@measure("label_copies")
def label_copies(tables: Tables, s: Settings) -> Findings:
    out = Findings()
    for t in tables:
        if not t.config.label:
            continue
        out.checked += 1
        out.items += [Finding(t.name, other, f"gives the label away: {how}", 1.0, basis)
                      for other, how, basis in copies_of_label(t, s)]
        if mix := label_mix(t, s):
            out.items.append(Finding(t.name, " + ".join(mix), "together give the label away: it "
                                     "is an exact weighted sum of them", 1.0))
    return out


# ------------------------------------------------------------------ classes and groups


@measure("balance")
def balance(tables: Tables, s: Settings) -> Findings:
    out = Findings()
    for t in tables:
        if not (label := t.config.label):
            continue
        c = t.columns[label]
        if not is_class(c):
            out.notes.append(f"{t.name}: {label} is a number with {c.distinct:,} values, "
                             "so class balance does not apply")
            continue
        out.checked += 1
        counts = c.raw.value_counts()
        even = counts.sum() / len(counts)
        small = counts.index[-1]
        ratio = float(counts.iloc[-1] / even)
        text = ", ".join(f"{show(t, label, v, s)} ×{n:,}" for v, n in
                         [*counts.head(3).items(), *counts.iloc[3:].tail(2).items()])
        thin = [v for v, n in counts.items() if n < s.limits["min_group_rows"]]
        if thin:
            rows = int(counts[thin].sum())
            out.items.append(Finding(
                t.name, label, f"{len(thin)} class(es) with fewer than "
                f"{s.limits['min_group_rows']:g} rows, too few to learn or judge",
                1.0, MEASURED, rows, text))
        elif ratio < s.limits["min_class_ratio"]:
            out.items.append(Finding(
                t.name, label, f"class {show(t, label, small, s)} has {counts.iloc[-1]:,} rows, "
                f"{ratio:.0%} of an even share", 1 - ratio, HEURISTIC, int(counts.iloc[-1]), text))
    return out


def is_class(c: Column) -> bool:
    return c.kind in {"category", "boolean"} or (c.kind == "numeric" and c.whole
                                                 and c.distinct <= 20)


@measure("thin_groups")
def thin_groups(tables: Tables, s: Settings) -> Findings:
    """Declared groups; without any but with a label, columns with a handful of categories."""
    out = Findings()
    least = s.limits["min_group_rows"]
    for t in tables:
        declared = t.config.groups
        guessed = [c.name for c in t.columns.values()
                   if t.config.label and c.kind == "category" and 2 <= c.distinct <= 12 and t.n >= 1000
                   and c.name not in (t.config.label, t.config.split)]
        for name in declared or guessed:
            out.checked += 1
            counts = t.columns[name].raw.value_counts()
            thin = counts[counts < least]
            if len(thin):
                text = ", ".join(f"{show(t, name, v, s)} ×{n:,}" for v, n in thin.items())
                out.items.append(Finding(
                    t.name, name, f"{len(thin)} of {len(counts)} groups have fewer than "
                    f"{least:g} rows", len(thin) / len(counts),
                    MEASURED if declared else HEURISTIC, int(thin.sum()), text[:300]))
    return out


# ------------------------------------------------------------------- reading, privacy


@measure("readable")
def readable(tables: Tables, s: Settings) -> Findings:
    out = Findings()
    for t in tables:
        out.checked += 1
        if t.skipped_lines:
            n = len(t.skipped_lines)
            out.items.append(Finding(t.name, "", "lines with the wrong number of fields, "
                                     "left out of every other check", n / (t.n + n), rows=n,
                                     examples="; ".join(t.skipped_lines[:3])))
        for name, problem in t.header_problems:
            out.items.append(Finding(t.name, name, f"column header: {problem}", 1.0))
    return out


@measure("personal")
def personal(tables: Tables, s: Settings) -> Findings:
    out = Findings()
    for t in tables:
        out.checked += len(t.columns)
        out.items += [Finding(t.name, c, f"looks like personal data, going by {why}"
                              if why.startswith("the") else f"looks like personal data: {why}",
                              1.0, HEURISTIC) for c, why in t.personal.items()]
    return out
