"""Which audits make up each category, and their weights.

The first four ask whether the data is fit for machine learning. Leakage follows the parts of
Kapoor and Narayanan's taxonomy (2023) that data alone can show. The next six are the DAMA UK
data quality dimensions, with the UK Government Data Quality Framework's definitions. The
weights are assay's own judgement of how much a failure hurts, not part of any publication. The
framework gives no way to combine dimensions, so there is no overall score.
"""

from __future__ import annotations

from typing import Any

LEARNING = "learning"
DIMENSIONS = "dimensions"
USE = "use"

CATEGORIES: list[dict[str, Any]] = [
    {"id": "labels", "title": "Labels", "part": LEARNING,
     "description": "Can the answers be trusted?",
     "auditRefs": [{"id": "missing-labels", "weight": 1}, {"id": "label-conflicts", "weight": 3},
                   {"id": "likely-label-errors", "weight": 3}]},
    {"id": "leakage", "title": "Leakage", "part": LEARNING,
     "description": "Would a good score on this data be honest?",
     "auditRefs": [{"id": "label-copies", "weight": 3}, {"id": "one-column-answers", "weight": 3},
                   {"id": "split-row-overlap", "weight": 3},
                   {"id": "split-entity-overlap", "weight": 3},
                   {"id": "split-time-order", "weight": 1}, {"id": "label-order", "weight": 1}]},
    {"id": "coverage", "title": "Coverage", "part": LEARNING,
     "description": "Does the training data look like what the model will meet?",
     "auditRefs": [{"id": "split-shift", "weight": 2}, {"id": "split-told-apart", "weight": 2},
                   {"id": "split-unseen-values", "weight": 2}, {"id": "drift-over-time", "weight": 2},
                   {"id": "class-balance", "weight": 1}, {"id": "thin-groups", "weight": 1}]},
    {"id": "signal", "title": "Signal", "part": LEARNING,
     "description": "Is there something to learn, and enough rows to learn and judge it?",
     "auditRefs": [{"id": "learnable", "weight": 3}, {"id": "enough-rows", "weight": 1},
                   {"id": "test-size", "weight": 2}, {"id": "weak-groups", "weight": 2},
                   {"id": "redundant-columns", "weight": 1},
                   {"id": "constant-columns", "weight": 1}]},
    {"id": "completeness", "title": "Completeness", "part": DIMENSIONS,
     "description": "Are the records and values that should be here, here?",
     "auditRefs": [{"id": "missing-values", "weight": 3}, {"id": "hidden-missing", "weight": 2},
                   {"id": "time-gaps", "weight": 1}]},
    {"id": "uniqueness", "title": "Uniqueness", "part": DIMENSIONS,
     "description": "Is each thing recorded once?",
     "auditRefs": [{"id": "key-unique", "weight": 3}, {"id": "duplicate-rows", "weight": 3},
                   {"id": "near-duplicate-rows", "weight": 1}]},
    {"id": "consistency", "title": "Consistency", "part": DIMENSIONS,
     "description": "Do values agree with each other, within and between tables?",
     "auditRefs": [{"id": "references-resolve", "weight": 3}, {"id": "mixed-types", "weight": 2},
                   {"id": "category-variants", "weight": 2}]},
    {"id": "timeliness", "title": "Timeliness", "part": DIMENSIONS,
     "description": "Is the data recent enough for its use?",
     "auditRefs": [{"id": "freshness", "weight": 3}, {"id": "future-dates", "weight": 1}]},
    {"id": "validity", "title": "Validity", "part": DIMENSIONS,
     "description": "Are values in the range and format they should be?",
     "auditRefs": [{"id": "impossible-values", "weight": 3}, {"id": "readable-file", "weight": 3},
                   {"id": "outliers", "weight": 1}]},
    {"id": "accuracy", "title": "Accuracy", "part": DIMENSIONS,
     "description": "Does the data match reality? No tool can tell from the data alone.",
     "auditRefs": [{"id": "checked-against-reality", "weight": 1}]},
    {"id": "documentation", "title": "Documentation", "part": USE,
     "description": "Can someone new use it properly? assay checks that the words exist, not that "
                    "they are right.",
     "auditRefs": [{"id": "doc-dictionary", "weight": 3}, {"id": "doc-description", "weight": 2},
                   {"id": "doc-owner", "weight": 2}, {"id": "doc-license", "weight": 2},
                   {"id": "doc-source", "weight": 1}, {"id": "doc-version", "weight": 1},
                   {"id": "personal-data", "weight": 2}]},
]
