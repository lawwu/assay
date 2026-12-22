"""The measurement registry, and how evidence is written down."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import pandas as pd

from assay.config import Settings
from assay.gatherers.base import Findings
from assay.gatherers.tables import Table, Tables

Measure = Callable[[Tables, Settings], Findings]
MEASURES: dict[str, Measure] = {}


def measure(id: str) -> Callable[[Measure], Measure]:
    def wrap(fn: Measure) -> Measure:
        MEASURES[id] = fn
        return fn
    return wrap


def show(t: Table, column: str, value: Any, s: Settings) -> str:
    """A data value for the report, hidden if the column looks personal or values are off."""
    if not s.examples or column in t.personal:
        return "(hidden)"
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return f"{int(value)}"
    if isinstance(value, (float, np.floating)):
        return f"{value:.6g}"
    if isinstance(value, pd.Timestamp):
        return str(value).removesuffix(" 00:00:00")
    text = str(value)
    return repr(text if len(text) <= 40 else text[:37] + "...") if isinstance(value, str) else text


def at_rows(t: Table, columns: Iterable[str], where: Any, s: Settings, limit: int = 3) -> str:
    """`row 12: 'x'` for the first few rows. Rows count from 1, after any header."""
    cols = list(columns)
    out = []
    for i in list(where)[:limit]:
        vals = ", ".join(show(t, c, t.columns[c].raw.iloc[i], s) for c in cols)
        out.append(f"row {i + 1}: {vals}" if cols else f"row {i + 1}")
    more = len(where) - limit
    return "; ".join(out) + (f"; and {more:,} more" if more > 0 else "")


def positions(mask: pd.Series | np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.asarray(mask, dtype=bool))
