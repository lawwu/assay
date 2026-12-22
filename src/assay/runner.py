"""Gather, measure, audit, score: produce the report object that every format renders."""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from assay import __version__, budget
from assay.advice import ADVICE, fix_first
from assay.audits import REGISTRY
from assay.categories import CATEGORIES
from assay.config import Settings
from assay.gatherers.base import GatherError
from assay.gatherers.docs import DocsGatherer
from assay.gatherers.tables import Tables, TablesGatherer
from assay.measures import MEASURES


def category_score(category: dict[str, Any], audits: dict[str, dict[str, Any]]) -> float | None:
    """Weighted mean of the scored audits, as Lighthouse does it: unscored ones drop out."""
    num = den = 0.0
    for ref in category["auditRefs"]:
        a = audits[ref["id"]]
        if a["scoreDisplayMode"] == "numeric":
            num += ref["weight"] * a["score"]
            den += ref["weight"]
    return round(num / den, 4) if den else None


def run(settings: Settings, log: Callable[[str], None] = lambda msg: None) -> dict[str, Any]:
    start = time.perf_counter()
    timing: dict[str, float] = {}

    def timed(name: str, fn: Callable[[], Any]) -> Any:
        t = time.perf_counter()
        try:
            return fn()
        finally:
            timing[name] = round(time.perf_counter() - t, 3)

    log("read tables")
    # Unlike the rest, this one may raise: with no readable data there is nothing to report.
    tables: Tables = timed("read", lambda: TablesGatherer().gather(settings, {}))
    artifacts: dict[str, Any] = {"tables": tables}
    warnings = list(tables.warnings)
    if not any(t.config.label for t in tables):
        warnings.append("No label declared, so most of the machine learning checks could not run. "
                        "Name the column a model would predict with --label or in assay.toml.")
    steps: dict[str, Callable[[], Any]] = {
        "docs": lambda: DocsGatherer().gather(settings, artifacts),
        **{name: (lambda fn=fn: fn(tables, settings)) for name, fn in MEASURES.items()}}
    for name, step in steps.items():
        log(f"measure {name}")
        try:
            artifacts[name] = timed(name, step)
        except Exception as e:
            artifacts[name] = GatherError(name, f"{type(e).__name__}: {e}")
            warnings.append(f"{name} failed: {type(e).__name__}: {e}")

    audits: dict[str, dict[str, Any]] = {}
    for aid, audit in REGISTRY.items():
        p = audit.execute(artifacts, settings)
        failed = p.score is not None and p.score < 1
        audits[aid] = {
            "id": aid, "title": audit.failure_title if failed else audit.title,
            "description": audit.description, "fix": ADVICE.get(aid, ""), "score": p.score, "scoreDisplayMode": p.mode,
            "displayValue": p.display, "basis": p.basis, "findings": p.items,
            "accepted": p.accepted, "notes": p.notes, "explanation": p.explanation,
            "tolerance": settings.tolerances[audit.tolerance] if audit.tolerance else None,
        }
    categories = {c["id"]: {**c, "score": category_score(c, audits)} for c in CATEGORIES}

    open_findings = [f for a in audits.values() for f in a["findings"] if f["score"] < 1]
    # Missing paperwork is easy to fix and would otherwise hide what the data itself lacks.
    scored = {k: c["score"] for k, c in categories.items()
              if c["score"] is not None and k != "documentation"}
    low = min(scored.values(), default=None)
    report: dict[str, Any] = {
        "assayVersion": __version__,
        "fetchTime": datetime.now(UTC).isoformat(timespec="seconds"),
        "target": settings.target.name,
        "configPath": settings.config_path.name if settings.config_path else None,
        "summary": {
            "weakest": [k for k, v in scored.items() if v == low], "weakestScore": low,
            "measured": sum(f["basis"] == "measured" for f in open_findings),
            "heuristic": sum(f["basis"] == "heuristic" for f in open_findings),
        },
        "recheck": getattr(artifacts["label_errors"], "recheck", []),
        "fixFirst": fix_first(audits, CATEGORIES),
        "tables": [_describe(t, tables) for t in tables],
        "categories": categories,
        "audits": audits,
        "runWarnings": warnings,
        "tolerances": {**settings.tolerances, **settings.limits},
    }
    report["budget"] = budget.evaluate(settings.budget, report) \
        if settings.budget.has_assertions else None
    report["timing"] = {**timing, "total": round(time.perf_counter() - start, 3)}
    return report


def _describe(t, tables: Tables) -> dict[str, Any]:
    """What assay took each table to be. Guesses are marked, since checks rest on them."""
    def said(value: str, guessed: bool) -> str:
        return f"{value} (guessed)" if value and guessed else value

    split = t.config.split or ""
    if tables.split and t.name in tables.split:
        split = said("train" if t.name == tables.split[0] else "test", tables.split_guessed)
    return {"name": t.name, "rows": t.n, "columns": len(t.columns),
            "key": said(" + ".join(t.key), t.key_guessed),
            "time": said(t.time_column or "", t.time_guessed),
            "label": t.config.label or "", "split": split}
