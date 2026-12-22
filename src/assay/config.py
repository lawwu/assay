"""Load a dataset's optional assay.toml. With no config, assay guesses and says so.

    [dataset]
    owner = "Data platform team"       # optional; else read from docs, Croissant, datapackage
    license = "CC-BY-4.0"
    source = "Exported nightly from the orders service"
    sample_rows = 100000               # rows for the checks that sample
    examples = true                    # false keeps every data value out of the report

    [tables.orders]                    # a file's name without its extension
    key = ["order_id"]                 # must be unique and never empty
    time_column = "ordered_at"
    max_age_days = 30                  # newest row may be at most this old
    label = "returned"
    split = "fold"                     # a column naming the train/test side of each row
    entity = ["customer_id"]           # must not sit on both sides of the split
    groups = ["region"]                # groups that must be large enough to judge
    exclude = ["notes"]                # columns to leave out of every check
    ranges = { quantity = [1, 500] }   # real limits; either end may be "" for none
    allowed = { status = ["paid", "refunded"] }

    [split]                            # or: the split is separate files
    train = "train"
    test = "test"

    [[references]]                     # every value here must exist there
    table = "orders"
    columns = ["customer_id"]
    to_table = "customers"
    to_columns = ["customer_id"]

    [[accept]]                         # a finding you looked at and decided is fine
    audit = "outliers"
    table = "orders"                   # optional
    column = "amount"                  # optional
    reason = "bulk orders are real"

    [accuracy]                         # rows someone compared with the real world
    checked = 200
    wrong = 3
    evidence = "docs/recheck-2026-11.md"

    [budget]
    min = { validity = 0.9 }
    audits = { "key-unique" = "error", "outliers" = "warn" }
    tolerances = { missing = [0.05, 0.5] }
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Any

# Every threshold a check uses, as (good, bad): a share at or under `good` scores 1, at or
# over `bad` scores 0, straight line between. They are assay's own judgement, not part of
# the published dimensions. Override them in [budget] tolerances.
DEFAULT_TOLERANCES: dict[str, tuple[float, float]] = {
    "missing": (0.05, 0.5),  # share of a column that is empty
    "hidden_missing": (0.0, 0.1),  # share of a column that is a stand-in for missing
    "time_gaps": (0.0, 0.1),  # share of expected periods with no rows
    "duplicates": (0.001, 0.05),  # share of rows that repeat an earlier row
    "near_duplicates": (0.001, 0.05),
    "key": (0.0, 0.01),  # share of rows whose key is empty or repeated
    "references": (0.0, 0.05),  # share of rows pointing at nothing
    "variants": (0.0, 0.05),  # share of rows using a variant spelling
    "mixed_types": (0.0, 0.05),  # share of a column that is the wrong type
    "impossible": (0.0, 0.01),  # share of a column outside its possible range
    "outliers": (0.0, 0.01),
    "future": (0.0, 0.01),
    "label_conflicts": (0.001, 0.05),  # share of labels that must be wrong or unlearnable
    "overlap": (0.001, 0.05),  # share of test rows or entities also in train
    "accuracy": (0.01, 0.1),  # share of rows found wrong in the [accuracy] check
    "time_order": (0.01, 0.5),  # share of test rows from before the end of train
    "missing_labels": (0.0, 0.2),  # share of rows without a label
    "label_errors": (0.0, 0.1),  # share of labels that look wrong at random
    "shift": (0.1, 0.5),  # how differently a column is spread, 0 to 1
    "unseen": (0.01, 0.1),  # share of held-out rows with a value train never saw
    "told_apart": (0.15, 0.7),  # 2 x AUC - 1 of a probe telling held-out rows from train
    "enough_rows": (0.03, 0.2),  # share of the label still gained by doubling the rows
    "test_margin": (0.05, 0.25),  # how far off a held-out score could be by luck
}
# Plain settings, also overridable in [budget] tolerances.
DEFAULT_LIMITS: dict[str, float] = {
    "min_group_rows": 30,  # fewer rows than this in a class or group is thin
    "min_class_ratio": 0.2,  # smallest class, as a share of an even split
    "outlier_gap": 3.0,  # times farther from the median than the next value in
    "same_correlation": 0.995,  # two columns this correlated carry one fact
    "leak_skill": 0.9,  # one column explaining this share of the label is suspect
    "leak_copy": 0.65,  # or this share of a class label, if its mistakes look random
    "leak_missing": 0.5,  # and so is one whose being empty explains this much
    "order_skill": 0.1,  # share of the label explained by a row's place in the file
    "probe_rows": 20_000,  # labeled rows the probe model learns from
}


@dataclass
class TableConfig:
    key: list[str] = field(default_factory=list)
    time_column: str | None = None
    max_age_days: float | None = None
    label: str | None = None
    split: str | None = None
    entity: list[str] = field(default_factory=list)
    groups: list[str] = field(default_factory=list)
    exclude: list[str] = field(default_factory=list)
    ranges: dict[str, list[Any]] = field(default_factory=dict)
    allowed: dict[str, list[Any]] = field(default_factory=dict)

    def columns(self) -> set[str]:
        one = [c for c in (self.time_column, self.label, self.split) if c]
        return {*self.key, *one, *self.entity, *self.groups, *self.ranges, *self.allowed}


@dataclass
class Reference:
    table: str
    columns: list[str]
    to_table: str
    to_columns: list[str]


@dataclass
class Accept:
    audit: str
    reason: str
    table: str | None = None
    column: str | None = None


@dataclass
class Accuracy:
    checked: int
    wrong: int
    evidence: str


@dataclass
class Budget:
    min: dict[str, float] = field(default_factory=dict)
    audits: dict[str, str] = field(default_factory=dict)

    @property
    def has_assertions(self) -> bool:
        return bool(self.min or self.audits)


@dataclass
class Settings:
    target: Path  # a file or a folder
    config_path: Path | None = None
    dataset: dict[str, str] = field(default_factory=dict)  # owner, license, source, ...
    sample_rows: int = 100_000
    examples: bool = True
    now: datetime = field(default_factory=datetime.now)
    tables: dict[str, TableConfig] = field(default_factory=dict)
    split: dict[str, str] = field(default_factory=dict)
    references: list[Reference] = field(default_factory=list)
    accept: list[Accept] = field(default_factory=list)
    accuracy: Accuracy | None = None
    budget: Budget = field(default_factory=Budget)
    tolerances: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_TOLERANCES))
    limits: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_LIMITS))

    @property
    def root(self) -> Path:
        return self.target if self.target.is_dir() else self.target.parent

    def table(self, name: str) -> TableConfig:
        return self.tables.get(name) or TableConfig()


def _build(cls, raw: Any, where: str):
    """A dataclass from a TOML table, refusing keys it does not know."""
    if not isinstance(raw, dict):
        raise ValueError(f"{where} must be a table")  # noqa: TRY004  (the CLI reports these)
    names = {f.name for f in fields(cls)}
    if unknown := set(raw) - names:
        raise ValueError(f"unknown setting(s) in {where}: {sorted(unknown)}")
    for f in fields(cls):
        if f.name in raw and str(f.type).startswith("list[str]"):
            v = raw[f.name]
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                raise ValueError(f"{where} {f.name} must be a list of names")
    try:
        return cls(**raw)
    except TypeError as e:
        raise ValueError(f"{where}: {e}") from None


def _tolerances(raw: dict[str, Any], s: Settings) -> None:
    for k, v in raw.items():
        if k in DEFAULT_TOLERANCES:
            if not (isinstance(v, list) and len(v) == 2 and 0 <= v[0] < v[1]):
                raise ValueError(f"tolerance {k} must be [good, bad] with 0 <= good < bad")
            s.tolerances[k] = (float(v[0]), float(v[1]))
        elif k in DEFAULT_LIMITS:
            s.limits[k] = float(v)
        else:
            raise ValueError(f"unknown tolerance {k!r}; known: "
                             f"{sorted([*DEFAULT_TOLERANCES, *DEFAULT_LIMITS])}")


def load(target: Path, config: Path | None = None, budget: Path | None = None) -> Settings:
    target = target.resolve()
    s = Settings(target=target)
    # A lone file does not pick up its folder's assay.toml, which may describe other tables.
    if config is None and target.is_dir() and (target / "assay.toml").exists():
        config = target / "assay.toml"
    raw: dict[str, Any] = {}
    if config is not None:
        raw = tomllib.loads(Path(config).read_text())
        s.config_path = Path(config).resolve()
    known = {"dataset", "tables", "split", "references", "accept", "accuracy", "budget"}
    if unknown := set(raw) - known:
        raise ValueError(f"unknown section(s): {sorted(unknown)}")

    ds = dict(raw.get("dataset", {}))
    s.sample_rows = int(ds.pop("sample_rows", s.sample_rows))
    s.examples = bool(ds.pop("examples", s.examples))
    if unknown := set(ds) - {"name", "description", "owner", "license", "source", "version"}:
        raise ValueError(f"unknown setting(s) in [dataset]: {sorted(unknown)}")
    s.dataset = {k: str(v) for k, v in ds.items()}
    s.tables = {k: _build(TableConfig, v, f"[tables.{k}]")
                for k, v in raw.get("tables", {}).items()}
    s.split = dict(raw.get("split", {}))
    if s.split and set(s.split) != {"train", "test"}:
        raise ValueError("[split] needs exactly train and test, each naming a table")
    s.references = [_build(Reference, r, "[[references]]") for r in raw.get("references", [])]
    for r in s.references:
        if len(r.columns) != len(r.to_columns) or not r.columns:
            raise ValueError("[[references]] columns and to_columns must pair up")
    s.accept = [_build(Accept, a, "[[accept]]") for a in raw.get("accept", [])]
    if "accuracy" in raw:
        s.accuracy = _build(Accuracy, raw["accuracy"], "[accuracy]")
        if not 0 <= s.accuracy.wrong <= s.accuracy.checked or s.accuracy.checked < 1:
            raise ValueError("[accuracy] needs checked >= 1 and 0 <= wrong <= checked")

    b = raw.get("budget", {})
    if budget is not None:
        b = tomllib.loads(Path(budget).read_text())
        b = b.get("budget", b)
    if unknown := set(b) - {"min", "audits", "tolerances"}:
        raise ValueError(f"unknown setting(s) in [budget]: {sorted(unknown)}")
    if bad := set(b.get("audits", {}).values()) - {"error", "warn", "off"}:
        raise ValueError(f"budget audit levels must be error, warn or off, got {sorted(bad)}")
    s.budget = Budget({k: float(v) for k, v in b.get("min", {}).items()},
                      dict(b.get("audits", {})))
    _tolerances(b.get("tolerances", {}), s)
    return s
