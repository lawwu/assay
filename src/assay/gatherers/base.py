"""Gatherers collect artifacts; audits only ever read artifacts (Lighthouse's split).

A gatherer that raises leaves a GatherError, and every audit that needs it reports an
error instead of a score. Adapted from plumb.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from assay.config import Settings

MEASURED = "measured"  # the finding is a fact about the data
HEURISTIC = "heuristic"  # the count is a fact; that it is a problem is a guess


@dataclass
class GatherError:
    gatherer: str
    message: str


@dataclass
class Finding:
    """One thing found in one place, with the evidence for it."""

    table: str
    column: str  # a column, several joined with " + ", or "" for the whole table
    what: str
    share: float  # of the rows (or test rows, or periods) looked at
    basis: str = MEASURED
    rows: int | None = None
    examples: str = ""


@dataclass
class Findings:
    """What a check looked at and what it found there. `checked` counts places with nothing
    wrong too, because the score depends on both."""

    checked: int = 0
    items: list[Finding] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    recheck: list[dict[str, Any]] = field(default_factory=list)  # rows for a person to look at
    summary: str = ""  # what to say when nothing is wrong


class Gatherer:
    name: str = ""

    def gather(self, settings: Settings, artifacts: dict[str, Any]) -> Any:
        raise NotImplementedError
