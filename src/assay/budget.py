"""CI assertions, after Lighthouse CI's ``assert`` block. Adapted from plumb.

    [budget]
    min = { uniqueness = 0.9 }                     # any category id, 0 to 1
    audits = { "key-unique" = "error" }            # must score 1; "warn" only reports
"""

from __future__ import annotations

from typing import Any

from assay.config import Budget


def evaluate(budget: Budget, report: dict[str, Any]) -> dict[str, Any]:
    results = []
    for key, minimum in budget.min.items():
        cat = report["categories"].get(key)
        actual = cat["score"] if cat else None
        # A category with nothing scored fails: a gate that checked nothing must not pass.
        results.append({"assertion": f"min.{key}", "level": "error",
                        "passed": actual is not None and actual >= minimum,
                        "expected": f">= {minimum:g}",
                        "actual": "unknown category" if cat is None else
                        "nothing scored" if actual is None else actual})
    for audit_id, level in budget.audits.items():
        if level == "off":
            continue
        a = report["audits"].get(audit_id)
        if a is None:
            results.append({"assertion": f"audits.{audit_id}", "level": "error", "passed": False,
                            "expected": "pass", "actual": "unknown audit"})
            continue
        ok = a["score"] is not None and a["score"] >= 1
        results.append({"assertion": f"audits.{audit_id}", "level": level, "passed": ok,
                        "expected": "pass", "actual": "pass" if ok else
                        a["displayValue"] or a["explanation"] or a["scoreDisplayMode"]})
    failed = [r for r in results if not r["passed"] and r["level"] == "error"]
    return {"assertions": results, "passed": not failed, "failed": len(failed),
            "warned": sum(not r["passed"] and r["level"] == "warn" for r in results)}
