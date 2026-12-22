"""What to do about each finding: one sentence, shown with it and in the "Fix first" list."""

from __future__ import annotations

from typing import Any

ADVICE: dict[str, str] = {
    "missing-labels": "Find out why these have no label, then label a random sample of them.",
    "label-conflicts": "Read a few pairs: correct the wrong label, or add the column that would "
                       "tell them apart.",
    "likely-label-errors": "Have a person recheck the rows in the recheck.csv beside this report, blind to the current label. "
                           "Fix the held-out labels first; they decide every score.",
    "label-copies": "Drop these columns before training.",
    "one-column-answers": "Find out when each is filled in. Drop it if that is after the outcome.",
    "label-order": "Shuffle before splitting, and leave the key out of the features.",
    "split-row-overlap": "Remove repeats before splitting, then split again.",
    "split-entity-overlap": "Split by entity, so each is wholly on one side.",
    "split-time-order": "If the model will predict the future, hold out the newest rows instead.",
    "split-shift": "Find out what changed. If held-out data is the real target, gather or weight "
                   "training rows to match it.",
    "split-told-apart": "Start with the columns under split-shift; if none stand out, look at "
                        "combinations and at how each side was collected.",
    "split-unseen-values": "Gather training rows with these values, or decide what the model "
                           "should do when it meets one.",
    "drift-over-time": "Hold out the newest rows to measure the cost, and plan to retrain.",
    "class-balance": "Gather more of the small classes or merge them, and report results per class.",
    "thin-groups": "Gather more rows for these groups, or make no claims about them.",
    "learnable": "Check that the label joined to the right rows; then look for better columns "
                 "before a better model.",
    "enough-rows": "Gathering more rows is likely to pay off.",
    "test-size": "Hold out more rows of the rarest class, or use cross-validation.",
    "weak-groups": "Check how these groups' labels and columns were collected, and report their "
                   "results separately.",
    "redundant-columns": "Keep one of each pair.",
    "constant-columns": "Drop them.",
    "missing-values": "Find out why they are missing before filling them in.",
    "hidden-missing": "Turn these into real missing values.",
    "time-gaps": "Check whether the feed stopped on those days.",
    "key-unique": "Find what produces the repeats, often a join, and fix it there.",
    "duplicate-rows": "Remove the repeats, before any split.",
    "near-duplicate-rows": "Read a few pairs and decide whether they are one record.",
    "references-resolve": "Find the missing parent rows; a join would silently drop these.",
    "category-variants": "Map each to one spelling.",
    "mixed-types": "Settle on one type or date format and convert.",
    "freshness": "Refresh the data, or raise max_age_days if this is old enough.",
    "future-dates": "Correct the dates; a split by time would put them in the wrong place.",
    "impossible-values": "Correct them or mark them missing.",
    "readable-file": "Fix the export; those lines are lost to every reader.",
    "outliers": "Check each against its source; a unit mix-up is the usual cause.",
    "checked-against-reality": "Correct the errors found and check a new sample.",
    "personal-data": "Drop or mask these columns unless the model needs them.",
}


# How much a lost point matters for training. Wrong answers and leaks make every score a lie, so
# they come before problems a model can partly live with. assay's own judgement.
URGENCY = {"labels": 4, "leakage": 4, "coverage": 2, "signal": 2, "documentation": 0}


def fix_first(audits: dict[str, dict[str, Any]], categories: list[dict[str, Any]],
              limit: int = 6) -> list[dict[str, Any]]:
    """The findings that cost a model most: the points an audit lost, times its weight, times the
    urgency of its category. Documentation is left out; it does not change what a model learns."""
    lost = []
    for c in categories:
        for ref in c["auditRefs"]:
            a = audits[ref["id"]]
            urgency = URGENCY.get(c["id"], 1)
            if urgency and a["score"] is not None and a["score"] < 1:
                lost.append((urgency * ref["weight"] * (1 - a["score"]), a))
    lost.sort(key=lambda x: -x[0])
    return [{"id": a["id"], "title": a["title"], "found": a["displayValue"], "basis": a["basis"],
             "fix": a["fix"]} for _, a in lost[:limit]]
