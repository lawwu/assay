"""Audits: pure functions of artifacts that turn findings into scores.

How a finding becomes a score, the same way for every check:
  1. Its share is scored by the check's (good, bad) tolerance: 1 at good, 0 at bad.
  2. A heuristic finding is squeezed into the upper half, so a guess can ask for a review
     but can never fail a dataset. Declaring the fact in assay.toml makes it measured.
  3. The audit scores halfway between its worst place and its average place, so one bad
     column in a wide table still shows, and many bad ones show more.

Score display modes are Lighthouse's: numeric, manual, informative, notApplicable, error.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from assay.config import Accept, Settings
from assay.gatherers.base import HEURISTIC, MEASURED, Finding, Findings, GatherError
from assay.gatherers.docs import Docs
from assay.gatherers.tables import Tables


@dataclass
class Product:
    score: float | None
    mode: str = "numeric"
    display: str = ""
    basis: str | None = None
    items: list[dict[str, Any]] = field(default_factory=list)
    accepted: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    explanation: str | None = None


class NotApplicable(Exception):
    """Raise from an audit when the dataset has nothing for it to audit."""


@dataclass
class Audit:
    id: str
    title: str
    failure_title: str
    description: str
    run: Callable[[dict[str, Any], Settings], Product]
    tolerance: str | None = None

    def execute(self, artifacts: dict[str, Any], settings: Settings) -> Product:
        try:
            return self.run(artifacts, settings)
        except NotApplicable as e:
            return Product(None, "notApplicable", explanation=str(e))
        except Exception as e:  # an audit bug must not sink the run
            return Product(None, "error", explanation=f"{type(e).__name__}: {e}")


REGISTRY: dict[str, Audit] = {}


def scale(share: float, tolerance: tuple[float, float]) -> float:
    good, bad = tolerance
    return min(1.0, max(0.0, (bad - share) / (bad - good)))


def finding_score(f: Finding, tolerance: tuple[float, float] | None) -> float:
    raw = 0.0 if tolerance is None else scale(f.share, tolerance)
    return 0.5 + raw / 2 if f.basis == HEURISTIC else raw


def _accepted(audit_id: str, f: Finding, accept: list[Accept]) -> str | None:
    for a in accept:
        if a.audit == audit_id and a.table in (None, f.table) and a.column in (None, f.column):
            return a.reason
    return None


def _row(f: Finding, score: float) -> dict[str, Any]:
    return {"table": f.table, "column": f.column, "what": f.what, "share": f.share,
            "rows": f.rows, "basis": f.basis, "examples": f.examples, "score": round(score, 3)}


def percent(share: float) -> str:
    if share == 0:
        return "0%"
    if share < 0.0001:
        return "<0.01%"
    return f"{share:.2%}" if share < 0.01 else f"{share:.1%}"


def from_findings(audit_id: str, found: Findings | GatherError, s: Settings,
                  tolerance: str | None, nothing: str) -> Product:
    if isinstance(found, GatherError):
        return Product(None, "error", explanation=found.message)
    if not found.checked and not found.items:
        if found.notes:
            return Product(None, "informative", found.notes[0] if len(found.notes) == 1 else "",
                           notes=found.notes, explanation=nothing)
        raise NotApplicable(nothing)
    tol = s.tolerances[tolerance] if tolerance else None
    items, accepted, places = [], [], {}
    for f in found.items:
        reason = _accepted(audit_id, f, s.accept)
        if reason is not None:
            accepted.append({**_row(f, 1.0), "reason": reason})
            continue
        score = finding_score(f, tol)
        items.append(_row(f, score))
        place = f.table, f.column
        places[place] = min(score, places.get(place, 1.0))
    items.sort(key=lambda i: (i["score"], -i["share"]))
    checked = max(found.checked, len(places), 1)
    worst = min(places.values(), default=1.0)
    mean = (sum(places.values()) + checked - len(places)) / checked
    score = round((worst + mean) / 2, 4)
    failing = [i for i in items if i["score"] < 1]
    display = ""
    if failing:
        top = failing[0]
        where = ".".join(x for x in (top["table"], top["column"]) if x)
        display = f"{where}: {top['what']}"
        if tol and top["share"] < 1 and "%" not in top["what"] and "points" not in top["what"]:
            display += f", {percent(top['share'])}"
        if len(failing) > 1:
            display += f" (and {len(failing) - 1} more)"
    elif items:
        display = "within tolerance"
    else:
        display = found.summary
    bases = {i["basis"] for i in failing}
    basis = "mixed" if len(bases) > 1 else bases.pop() if bases else None
    return Product(score, "numeric", display, basis, items, accepted, found.notes)


def check(id: str, title: str, failure_title: str, description: str, *,
          tolerance: str | None = None, nothing: str = "nothing here to check",
          measure: str | None = None) -> None:
    key = measure or id.replace("-", "_")

    def run(artifacts: dict[str, Any], s: Settings) -> Product:
        return from_findings(id, artifacts[key], s, tolerance, nothing)
    REGISTRY[id] = Audit(id, title, failure_title, description, run, tolerance)


NO_LABEL = "no label declared; pass --label or set label in assay.toml"
NO_SPLIT = "no train/test split declared or found"

# ------------------------------------------------------------------ completeness
check("missing-values", "Few values are missing", "Columns with many missing values",
      "The share of each column that is empty. Up to 5% scores full marks; half or more scores "
      "zero. Some columns are rightly sparse (an end date, a second address): accept those with "
      "a reason.", tolerance="missing", measure="missing")
check("hidden-missing", "No stand-ins for missing values",
      "Values that look like stand-ins for missing",
      "Text such as '?' or 'unknown', codes such as -999 that repeat far from everything else, "
      "and default dates such as 1970-01-01. pandas already reads NA, N/A, null and None in a CSV "
      "as missing, so those count under missing values.", tolerance="hidden_missing")
check("time-gaps", "No days without rows", "Days with no rows",
      "For tables whose rows arrive nearly every day, days (or weekdays) with none at all.",
      tolerance="time_gaps", nothing="no time column with rows nearly every day")
# -------------------------------------------------------------------- uniqueness
check("key-unique", "Keys are unique and never empty", "Keys repeat or are empty",
      "The key identifies one row. Without a declared key, assay guesses one from the name "
      "(id, order_id in orders).", tolerance="key", measure="key",
      nothing="no key declared, and none could be guessed")
check("duplicate-rows", "No repeated rows", "Repeated rows",
      "Rows identical in every column, and rows identical in all but the key. The number "
      "expected by chance allows for columns that move together in pairs; when it is close to the "
      "number found, a repeat is only a hint.", tolerance="duplicates", measure="duplicates")
check("near-duplicate-rows", "No almost-repeated rows", "Almost-repeated rows",
      "Rows alike in all but one column, or alike once case, spaces and digits past the 4th are "
      "ignored. Only for tables with 5 or more varying columns, and only when chance does not "
      "explain it.", tolerance="near_duplicates", measure="near_duplicates",
      nothing="needs 5 or more varying columns besides the key and time")
# ------------------------------------------------------------------- consistency
check("references-resolve", "References between tables resolve", "References that lead nowhere",
      "Every value should exist in the table it points at. Undeclared references are guessed "
      "from matching key names and skipped if most values miss.", tolerance="references",
      measure="references", nothing="no reference declared, and none could be guessed")
check("category-variants", "Each category has one spelling", "Categories spelled several ways",
      "Values that match once case, spaces and punctuation are ignored, and rare values one "
      "letter from a common one.", tolerance="variants", measure="variants",
      nothing="no text column with repeating categories")
check("mixed-types", "Each column holds one type", "Columns that mix types or date formats",
      "Text in number or date columns, several date formats in one column, day-first mixed with "
      "month-first, and an id stored as text in one table and a number in another.",
      tolerance="mixed_types")
# -------------------------------------------------------------------- timeliness
check("freshness", "The newest row is recent enough", "The newest row is too old",
      "Scored only where max_age_days is set, because how old is too old depends on the use. "
      "Otherwise the newest row is shown.", measure="freshness", tolerance=None,
      nothing="no time column declared, and no table has exactly one date column")
check("future-dates", "No dates in the future", "Dates in the future",
      "Dates after today, except in columns named for the future (due, expiry, scheduled...).",
      tolerance="future", measure="future", nothing="no date columns")
# ---------------------------------------------------------------------- validity
check("readable-file", "Every line and header reads cleanly", "Lines or headers that do not read",
      "Lines with the wrong number of fields, and blank, repeated or numeric column names.",
      measure="readable", tolerance=None)
check("impossible-values", "No impossible values", "Values that cannot be right",
      "Values outside declared ranges or allowed lists, infinities, and values outside what a "
      "column's name implies (an age of 230, a latitude of 95).", tolerance="impossible",
      measure="impossible")
check("outliers", "No values standing alone", "Values standing alone, far from the rest",
      "More than 3 interquartile ranges outside the middle half, and at least 3 times as far from "
      "the median as the next value in. A long unbroken tail does not count.",
      tolerance="outliers", nothing="no number column with enough different values")
# ------------------------------------------------------------------------- labels
check("missing-labels", "Every row has a label", "Rows without a label",
      "Rows a model cannot learn from. Ask why they are missing: if only easy or old cases were "
      "labeled, the rest are not like them.", tolerance="missing_labels", nothing=NO_LABEL)
check("label-conflicts", "Identical features have one answer",
      "Identical features with different answers",
      "Rows alike in every feature but labeled differently. That they conflict is a fact; "
      "whether the label is wrong or a feature is missing takes a person.",
      tolerance="label_conflicts", nothing=NO_LABEL)
check("likely-label-errors", "No sign of random label errors", "Labels that look wrong",
      "A small model (the probe) predicts each row's label without having seen the row. Labels "
      "wrong at random show up as disagreement that does not fade on the rows the probe is surest "
      "of. An outcome that is partly luck looks the same. For a number label: answers standing "
      "far from the prediction.", tolerance="label_errors", measure="label_errors",
      nothing=NO_LABEL)
# -------------------------------------------------------------------------- leakage
check("label-copies", "No column copies the label", "Columns that copy the label",
      "A feature identical to the label, one-to-one with it, or correlated above 0.995, or number "
      "columns that add up to it.", nothing=NO_LABEL)
check("one-column-answers", "No column nearly settles the label alone",
      "Columns that nearly settle the label alone",
      "Columns that by themselves explain 90% of the label, or half of it just by being filled in "
      "or empty. Also columns that look like a copy of the label with mistakes in it: they explain "
      "65% and are wrong at random, where an honest predictor is mostly wrong where the classes "
      "meet, or follow a number label almost exactly in 80% of rows. Some are honest; ask of each whether it is known when the prediction is made.",
      measure="giveaways", nothing=NO_LABEL)
check("label-order", "File order says nothing about the label",
      "The label can be read from the row's place or key",
      "In a file sorted by label, an unshuffled split gets different classes on each side, and "
      "a key left in as a feature leaks the answer. Skipped for tables in time order.",
      nothing=NO_LABEL)
check("split-row-overlap", "No held-out row repeats a training row",
      "Held-out rows that repeat training rows",
      "Held-out rows whose features all appear together in train, or all but one do.",
      tolerance="overlap", measure="split_rows", nothing=NO_SPLIT)
check("split-entity-overlap", "Each entity is on one side of the split",
      "The same entity on both sides of the split",
      "The same customer, patient or device in train and held-out data lets a model recognize "
      "rather than predict. Without a declared entity, id-named columns are tried.",
      tolerance="overlap", measure="split_entities",
      nothing="no split, or no entity declared and no repeating id column")
check("split-time-order", "Held-out rows come after train", "Held-out rows from before train ends",
      "Matters when the model will predict the future; a random split can be right otherwise.",
      tolerance="time_order", measure="split_time",
      nothing="no split with a time column on both sides")
# ------------------------------------------------------------------------- coverage
check("split-shift", "Held-out rows look like train, column by column",
      "Columns spread differently in held-out rows",
      "For numbers, the largest gap between the two running shares (Kolmogorov-Smirnov); for "
      "categories, the share of rows that would have to move. The label counts as a column. After "
      "a split by time some shift is normal: it is what the model will face.",
      tolerance="shift", nothing=NO_SPLIT)
check("split-told-apart", "Held-out rows cannot be told from train",
      "Held-out rows can be told from train",
      "A probe tries to say which side each row is from. It sees shifts in combinations of columns "
      "that no single column shows.", tolerance="told_apart",
      nothing="no split with 200 rows on both sides")
check("split-unseen-values", "Train covers the values in held-out rows",
      "Held-out values that train never covers",
      "Categories train never has, and numbers outside its range. A model can only guess there.",
      tolerance="unseen", measure="split_unseen", nothing=NO_SPLIT)
check("drift-over-time", "The newest rows look like the older ones",
      "The newest rows look different",
      "The newest fifth against everything before it. A season can cause this as well as a real "
      "change; either way a model trained on the past meets it.", tolerance="shift",
      measure="drift", nothing="no labeled table with a time column and 500 rows")
check("class-balance", "Classes are large enough", "Small classes",
      "Classes with fewer than 30 rows, or a smallest class under a fifth of an even share.",
      measure="balance", nothing=NO_LABEL)
check("thin-groups", "Groups are large enough", "Groups with too few rows",
      "Groups with fewer than 30 rows are too small to judge anything about. Declare groups to "
      "pick which columns matter; with only a label, columns with 2 to 12 categories are used.",
      nothing="no groups or label declared")
# --------------------------------------------------------------------------- signal
check("learnable", "The columns say something about the label",
      "Nothing here predicts the label",
      "Whether a small model beats guessing, judged on rows it did not see. A better model may "
      "find what this one missed, and this one cannot read free text.", measure="signal",
      nothing=NO_LABEL)
check("enough-rows", "More rows would add little", "More rows would still help",
      "How much more of the label the probe explains when its training rows double.",
      tolerance="enough_rows", nothing=NO_LABEL)
check("test-size", "The held-out set is big enough to trust",
      "A held-out set too small to trust",
      "How far off a score could be by luck (95%), for recall on the rarest class or for a number's "
      "error. Rows that are not independent make it worse than this.", tolerance="test_margin",
      nothing="no split with a label")
check("weak-groups", "The label is as predictable in every group",
      "Groups where the label is much harder to predict",
      "Groups of 100 or more rows where the columns explain under half as much as they do "
      "overall. Often a group whose data was collected differently.", nothing=NO_LABEL)
check("redundant-columns", "No two columns carry one fact", "Columns that repeat another column",
      "Identical columns, one-to-one pairs (a code and its name) and correlations above 0.995.",
      measure="redundant")
check("constant-columns", "Every column varies", "Columns that hardly vary",
      "One value in every row, or in at least 99.9% of them.", measure="constant")


# ---------------------------------------------------------------------- accuracy
def _accuracy(artifacts: dict[str, Any], s: Settings) -> Product:
    a = s.accuracy
    if a is None:
        return Product(None, "manual", "not checked", explanation="No tool can see this in the "
                       "data. Draw 100 or more random rows, compare them with the source or the "
                       "real thing, and record the result under [accuracy] in assay.toml.")
    p, n, z = a.wrong / a.checked, a.checked, 1.96  # Wilson score interval, upper end
    upper = (p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) \
        / (1 + z * z / n)
    return Product(round(scale(p, s.tolerances["accuracy"]), 4), "numeric",
                   f"{a.wrong} of {a.checked} rows wrong (95% sure it is under {upper:.1%})",
                   "attested", notes=[f"recorded by a person: {a.evidence}"])


REGISTRY["checked-against-reality"] = Audit(
    "checked-against-reality", "Values match the real world", "Values do not match the real world",
    "Whether the data is true. Needs someone to compare a sample of rows with the source.",
    _accuracy, "accuracy")


# ----------------------------------------------------------------- documentation
def _doc(key: str, missing: str) -> Callable[[dict[str, Any], Settings], Product]:
    def run(artifacts: dict[str, Any], s: Settings) -> Product:
        d = artifacts["docs"]
        if isinstance(d, GatherError):
            return Product(None, "error", explanation=d.message)
        assert isinstance(d, Docs)
        fact = d.facts.get(key)
        if fact is None:
            looked = ", ".join(d.files) or "no README, LICENSE, data dictionary, Croissant or " \
                "datapackage.json file found"
            return Product(0.0, "numeric", missing, MEASURED, notes=[f"looked in: {looked}"])
        return Product(1.0, "numeric", f"{fact.where}: {fact.text[:90]}", fact.basis)
    return run


def _dictionary(artifacts: dict[str, Any], s: Settings) -> Product:
    d, tables = artifacts["docs"], artifacts["tables"]
    if isinstance(d, GatherError):
        return Product(None, "error", explanation=d.message)
    assert isinstance(d, Docs) and isinstance(tables, Tables)
    names = sorted({c for t in tables for c in t.columns})
    without = [c for c in names if c not in d.described]
    share = 1 - len(without) / max(len(names), 1)
    where = sorted({w.split(":")[0] for w in d.described.values()})
    notes = [f"described in: {', '.join(where)}"] if where else []
    if without and d.described:
        notes.append(f"not described: {', '.join(without[:15])}"
                     + (f" and {len(without) - 15} more" if len(without) > 15 else ""))
    prose = any(":" in w for w in d.described.values())
    return Product(round(share, 4), "numeric", f"{len(names) - len(without)} of {len(names)} "
                   "columns described", HEURISTIC if prose else MEASURED, notes=notes)


for _id, _title, _fail, _desc, _key, _none in [
    ("doc-description", "Says what the dataset is", "No description",
     "What the rows are and why the data was gathered (Datasheets: Motivation, Composition).",
     "description", "no description found"),
    ("doc-owner", "Names an owner", "No owner",
     "Who made the data or answers for it (Datasheets: Maintenance; Croissant: creator).",
     "owner", "no owner found"),
    ("doc-license", "States a license", "No license",
     "What others may do with it (Datasheets: Distribution; Croissant: license).",
     "license", "no license found"),
    ("doc-source", "Says where the data came from", "No source",
     "How the data was collected (Datasheets: Collection Process).", "source", "no source found"),
    ("doc-version", "Carries a version or date", "No version or date",
     "Which release this is (Croissant: version, datePublished).", "version",
     "no version or date found"),
]:
    REGISTRY[_id] = Audit(_id, _title, _fail, _desc, _doc(_key, _none))
REGISTRY["doc-dictionary"] = Audit(
    "doc-dictionary", "Every column is explained", "Columns nobody explained",
    "The share of columns described in a data dictionary, README, Croissant or datapackage file.",
    _dictionary)
check("personal-data", "No personal data columns", "Columns that look like personal data",
      "Judged by column name and by values shaped like emails, phone or Social Security numbers. "
      "Their values are never shown in this report.", measure="personal")
