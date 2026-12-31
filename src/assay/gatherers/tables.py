"""Read the target into tables, and work out what each column is.

Reading is where a CSV's problems get hidden, so this keeps what pandas would smooth
over: lines it had to skip, blank and repeated headers, and encodings that failed.
"""

from __future__ import annotations

import csv
import itertools
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from assay.config import Settings, TableConfig
from assay.gatherers.base import Gatherer

SUFFIXES = {".csv", ".tsv", ".tab", ".parquet", ".pq", ".feather"}
SPLIT_NAMES = {"train": "train", "training": "train", "test": "test", "testing": "test"}
# Files that describe the data rather than being it.
DOC_STEM = re.compile(r"dictionary|codebook|schema|metadata", re.IGNORECASE)

DATE_PATTERNS = {
    "YYYY-MM-DD": r"\d{4}-\d{1,2}-\d{1,2}",
    "YYYY-MM-DD hh:mm": r"\d{4}-\d{1,2}-\d{1,2}[ T]\d{1,2}:\d{2}.*",
    "YYYY/MM/DD": r"\d{4}/\d{1,2}/\d{1,2}(?: .*)?",
    "a/b/YYYY": r"\d{1,2}/\d{1,2}/\d{2,4}(?: .*)?",
    "a-b-YYYY": r"\d{1,2}-\d{1,2}-\d{4}(?: .*)?",
    "a.b.YYYY": r"\d{1,2}\.\d{1,2}\.\d{4}(?: .*)?",
    "D Mon YYYY": r"\d{1,2}[ -][A-Za-z]{3,9}[ -]\d{2,4}(?: .*)?",
    "Mon D, YYYY": r"[A-Za-z]{3,9} \d{1,2},? \d{4}(?: .*)?",
}
ANY_DATE = "|".join(DATE_PATTERNS.values())


@dataclass
class Column:
    name: str
    kind: str  # numeric | datetime | boolean | category | text | empty
    values: pd.Series  # parsed to its kind; what does not parse is missing
    raw: pd.Series
    missing: float
    distinct: int
    stray: pd.Series | None = None  # raw values that did not parse as the column's kind
    whole: bool = False  # numeric with no fractions
    formats: pd.Series | None = None  # for dates read from text, each value's format
    hashed: np.ndarray | None = None  # filled in by measures.hashing.column_hash


@dataclass
class Table:
    name: str
    path: Path
    df: pd.DataFrame
    config: TableConfig
    columns: dict[str, Column] = field(default_factory=dict)
    skipped_lines: list[str] = field(default_factory=list)
    header_problems: list[tuple[str, str]] = field(default_factory=list)
    key: list[str] = field(default_factory=list)  # declared, else guessed
    key_guessed: bool = False
    time_column: str | None = None
    time_guessed: bool = False
    personal: dict[str, str] = field(default_factory=dict)  # column -> why it looks personal
    cache: dict[str, Any] = field(default_factory=dict)  # work that several checks share

    @property
    def n(self) -> int:
        return len(self.df)


@dataclass
class Tables:
    tables: dict[str, Table]
    split: tuple[str, str] | None = None  # (train table, test table)
    split_guessed: bool = False
    warnings: list[str] = field(default_factory=list)

    def __iter__(self):
        return iter(self.tables.values())


def is_text(s: pd.Series) -> bool:
    """pandas 3 reads text as its own str dtype, so never compare a dtype with object."""
    return not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)
                or pd.api.types.is_datetime64_any_dtype(s))


def words(name: str) -> list[str]:
    """customerID, customer_id and customer-id all give [customer, id]."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(name))
    return [w for w in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if w]


def is_id_name(name: str) -> bool:
    w = words(name)
    return bool(w) and w[-1] in {"id", "key", "uuid", "guid"}


# ------------------------------------------------------------------------- reading


def _delimiter(line: str) -> str:
    counts = {d: line.count(d) for d in (",", ";", "\t", "|")}
    best = max(counts, key=lambda d: counts[d])
    return best if counts[best] else ","


ROW_NAME = "row_name"


def _has_row_names(path: Path, sep: str, encoding: str) -> bool:
    """R writes row names with no name for them in the header. Read plainly, such a file has
    every column shifted one place. A row that merely ends in a separator is not that."""
    with path.open(encoding=encoding, newline="") as f:
        lines = list(itertools.islice(csv.reader(f, delimiter=sep), 50))
    rows = [r for r in lines[1:] if r]
    return bool(rows) and ROW_NAME not in lines[0] and all(
        len(r) == len(lines[0]) + 1 for r in rows) and any(r[-1].strip() for r in rows)


def _read_csv(path: Path) -> tuple[pd.DataFrame, list[str], list[tuple[str, str]], list[str]]:
    notes, encoding = [], "utf-8-sig"
    try:
        with path.open(encoding=encoding, newline="") as f:
            header = f.readline()
            for _ in f:  # decoding the whole file is the only sure test
                pass
    except UnicodeDecodeError:
        encoding = "latin-1"
        notes.append(f"{path.name} is not UTF-8; read as Latin-1, so check accented letters")
        with path.open(encoding=encoding, newline="") as f:
            header = f.readline()
    sep = "\t" if path.suffix.lower() in {".tsv", ".tab"} else _delimiter(header)
    named = _has_row_names(path, sep, encoding)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        df = pd.read_csv(path, sep=sep, encoding=encoding, low_memory=False,
                         index_col=None if named else False, on_bad_lines="warn")
    if named:
        df = df.rename_axis(ROW_NAME).reset_index()
        notes.append(f"{path.name}: rows have one more value than the header has names, as R "
                     f"writes them; read the first value as {ROW_NAME}")
    skipped = [ln for w in caught if issubclass(w.category, pd.errors.ParserWarning)
               for ln in str(w.message).splitlines() if ln.startswith("Skipping line")]
    names = pd.read_csv(path, sep=sep, encoding=encoding, header=None, nrows=1,
                        dtype=str).iloc[0]
    return df, skipped, _header_problems(names), notes


def _header_problems(names: pd.Series) -> list[tuple[str, str]]:
    out = []
    seen: set[str] = set()
    for i, v in enumerate(names):
        name = "" if pd.isna(v) else str(v)
        if not name.strip():
            out.append((f"column {i + 1}", "no name"))
        elif name != name.strip():
            out.append((name, "spaces around the name"))
        elif re.fullmatch(r"-?\d+(\.\d+)?", name) and not re.fullmatch(r"(19|20)\d\d", name):
            out.append((name, "a number as a name; is the header row missing?"))
        if name.strip() and name.strip().casefold() in seen:
            out.append((name, "name used more than once"))
        seen.add(name.strip().casefold())
    return out


def _tidy(df: pd.DataFrame) -> pd.DataFrame:
    """Make nested, decimal and date-object columns (Parquet has them) ordinary."""
    for c in df.columns:
        s = df[c]
        if isinstance(s.dtype, pd.CategoricalDtype):
            df[c] = s.astype(s.cat.categories.dtype)
        elif isinstance(s.dtype, pd.DatetimeTZDtype):
            df[c] = s.dt.tz_convert("UTC").dt.tz_localize(None)
        elif is_text(s):
            first = next((v for v in s.head(1000) if v is not None and v is not pd.NA
                          and not (isinstance(v, float) and np.isnan(v))), None)
            if isinstance(first, (list, dict, tuple, set, np.ndarray)):
                df[c] = s.map(lambda v: None if v is None else str(v))
            elif type(first).__name__ == "Decimal":
                df[c] = pd.to_numeric(s, errors="coerce")
            elif type(first).__name__ == "date":
                df[c] = pd.to_datetime(s, errors="coerce")
    return df


def read(path: Path) -> tuple[pd.DataFrame, list[str], list[tuple[str, str]], list[str]]:
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        df = pd.read_parquet(path)
    elif suffix == ".feather":
        df = pd.read_feather(path)
    else:
        return _read_csv(path)
    problems = _header_problems(pd.Series([str(c) for c in df.columns]))
    df = df.reset_index(drop=isinstance(df.index, pd.RangeIndex))
    df.columns = [str(c) for c in df.columns]
    return df, [], problems, []


# ------------------------------------------------------------------------- columns


def _text_column(name: str, s: pd.Series, missing: float, sample: int) -> Column:
    text = s.where(s.isna(), s.astype(str)).astype("str")
    present = text.dropna()
    head = present if len(present) <= sample else present.sample(sample, random_state=0)
    head = head.str.strip()
    distinct = int(text.nunique())
    if head.str.fullmatch(ANY_DATE).mean() >= 0.8:
        values, formats = parse_dates(text)
        stray = present[values[present.index].isna()]
        return Column(name, "datetime", values, text, missing, distinct, stray,
                      formats=formats)
    if pd.to_numeric(head, errors="coerce").notna().mean() >= 0.8:
        values = pd.to_numeric(text.str.strip(), errors="coerce").astype(float)
        stray = present[values[present.index].isna()]
        return Column(name, "numeric", values, text, missing, distinct, stray,
                      bool((values.dropna() % 1 == 0).all()))
    kind = "category" if distinct <= max(50, 0.05 * len(present)) and distinct <= 5000 else "text"
    return Column(name, kind, text, text, missing, distinct)


def parse_dates(text: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Dates and the format family of each value, worked out once per distinct value.

    Day-first or month-first is settled by the values: a first part over 12 anywhere, and no
    second part over 12, means day-first."""
    codes, uniques = pd.factorize(text)
    t = pd.Series(uniques, dtype="str").str.strip()
    out = pd.Series(pd.NaT, index=t.index, dtype="datetime64[us]")
    family_of = pd.Series(None, index=t.index, dtype="object")
    left = t
    for family, pattern in DATE_PATTERNS.items():
        if left.empty:
            break
        hit = left.str.fullmatch(pattern).fillna(False).astype(bool)
        if not hit.any():
            continue
        part, left = left[hit], left[~hit]
        family_of[part.index] = family
        dayfirst = False
        if family[0] == "a":
            first, second = date_parts(part)
            dayfirst = bool((first > 12).any() and not (second > 12).any())
        iso = family.startswith("YYYY-MM-DD")
        # A column of one ISO layout parses fast; anything else goes value by value.
        parsed = pd.to_datetime(part, errors="coerce", utc=True, dayfirst=dayfirst,
                                format="ISO8601" if iso else "mixed")
        out[part.index] = parsed.dt.tz_localize(None).astype("datetime64[us]")
    back = np.where(codes < 0, len(t), codes)  # missing values point one past the end
    dates = np.append(out.to_numpy(), np.datetime64("NaT", "us"))[back]
    families = np.array([*family_of, None], dtype=object)[back]
    return pd.Series(dates, index=text.index), pd.Series(families, index=text.index)


def date_parts(part: pd.Series) -> tuple[pd.Series, pd.Series]:
    got = part.str.extract(r"^(\d{1,2})[/.-](\d{1,2})[/.-]").astype(float)
    return got[0], got[1]


def make_column(name: str, s: pd.Series, sample: int) -> Column:
    missing = float(s.isna().mean()) if len(s) else 0.0
    if s.notna().sum() == 0:
        return Column(name, "empty", s, s, missing, 0)
    if pd.api.types.is_bool_dtype(s):
        return Column(name, "boolean", s, s, missing, int(s.nunique()))
    if pd.api.types.is_datetime64_any_dtype(s):
        return Column(name, "datetime", s, s, missing, int(s.nunique()))
    if pd.api.types.is_numeric_dtype(s):
        values = s.astype(float) if pd.api.types.is_extension_array_dtype(s) else s
        finite = values[np.isfinite(values.to_numpy(dtype=float, na_value=np.nan))]
        whole = pd.api.types.is_integer_dtype(s) or bool((finite % 1 == 0).all())
        return Column(name, "numeric", values, s, missing, int(s.nunique()), whole=whole)
    return _text_column(name, s, missing, sample)


# ------------------------------------------------------------------- personal data

PERSON_NAME = re.compile(
    r"e ?mail|ssn|social security|(home |mobile |cell )?phone( number)?|mobile|"
    r"(first|last|full|middle|maiden|sur) ?name|(street|home|mailing|billing|shipping) address|"
    r"date of birth|dob|birth ?(date|day)|passport|driver'?s? licen[sc]e|"
    r"credit card|card number|iban|ip address|ip", re.IGNORECASE)
PERSON_VALUE = {
    "email addresses": r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}",
    "US Social Security numbers": r"\d{3}-\d{2}-\d{4}",
    "phone numbers": r"(?:\+\d{1,3}[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}",
}


def personal_columns(t: Table) -> dict[str, str]:
    """Columns that look like personal data, by name or by a sample of their values. A bare
    `name` or `address` counts only beside another personal column: airports have names too."""
    out: dict[str, str] = {}
    for name, c in t.columns.items():
        if c.kind in {"category", "text"}:
            head = c.raw.dropna().head(500).str.strip()
            for what, pattern in PERSON_VALUE.items():
                if len(head) and head.str.fullmatch(pattern).mean() > 0.5:
                    out[name] = f"values look like {what}"
        phrase = " ".join(words(name))
        if name not in out and re.search(rf"\b(?:{PERSON_NAME.pattern})\b", phrase, re.IGNORECASE):
            out[name] = "the column name"
    if out:
        for name in t.columns:
            if name not in out and words(name) in (["name"], ["address"], ["customer", "name"]):
                out[name] = "the column name, beside other personal columns"
    return out


# --------------------------------------------------------------------- the gatherer


def _guess_key(t: Table) -> list[str]:
    """`id`, or `<table>_id`, or an id-named column unique in at least 95% of rows, or a short
    code that never repeats."""
    stem = words(t.name)
    for name, c in t.columns.items():
        w = words(name)
        own = w == ["id"] or (is_id_name(name) and w[:-1] and stem
                              and w[:-1][-1].rstrip("s") == stem[-1].rstrip("s"))
        if own and c.distinct >= 0.5 * t.n:
            return [name]
    for name, c in t.columns.items():
        if is_id_name(name) and t.n and c.distinct >= 0.95 * t.n:
            return [name]
    for name, c in t.columns.items():
        if is_row_number(c):
            return [name]
    # A code such as a tail number or an airport's letters: text, unique in every row.
    for name, c in t.columns.items():
        if t.n >= 10 and c.kind in {"category", "text"} and c.distinct == t.n \
                and c.raw.str.len().max() <= 20 and not c.raw.str.contains(" ").any():
            return [name]
    return []


def is_row_number(c: Column) -> bool:
    """Whole numbers going up by one from each row to the next."""
    if c.kind != "numeric" or not c.whole or c.missing or c.distinct != len(c.values) \
            or c.distinct < 10:
        return False
    return bool((np.diff(c.values.to_numpy(dtype=float)) == 1).all())


def _guess_time(t: Table) -> str | None:
    """Only when there is exactly one date column is it safe to call it the time column."""
    dates = [c.name for c in t.columns.values() if c.kind == "datetime"]
    return dates[0] if len(dates) == 1 else None


class TablesGatherer(Gatherer):
    name = "tables"

    def gather(self, settings: Settings, artifacts: dict[str, Any]) -> Tables:
        if settings.target.is_file():
            paths = [settings.target]
        else:
            paths = sorted(p for p in settings.target.rglob("*")
                           if p.suffix.lower() in SUFFIXES and p.is_file()
                           and not any(part.startswith(".")
                                       for part in p.relative_to(settings.target).parts)
                           and not DOC_STEM.search(p.stem))
        if not paths:
            raise ValueError(f"no CSV, TSV, Parquet or Feather file in {settings.target}")
        out = Tables({})
        for path in paths:
            name = path.stem
            if name in out.tables:  # two folders with the same file name
                name = str(path.relative_to(settings.root).with_suffix(""))
            df, skipped, headers, notes = read(path)
            cfg = settings.table(name)
            if absent := cfg.columns() - set(df.columns):
                raise ValueError(f"no column {', '.join(sorted(absent))} in {path.name}; it has "
                                 f"{', '.join(map(str, df.columns))}")
            df = _tidy(df.drop(columns=[c for c in cfg.exclude if c in df.columns]))
            t = Table(name, path, df, cfg, skipped_lines=skipped, header_problems=headers)
            t.columns = {c: make_column(c, df[c], settings.sample_rows) for c in df.columns}
            t.key, t.time_column = list(cfg.key), cfg.time_column
            if not t.key:
                t.key = _guess_key(t)
                t.key_guessed = bool(t.key)
            if not t.time_column:
                t.time_column = _guess_time(t)
                t.time_guessed = bool(t.time_column)
            elif t.columns[t.time_column].kind != "datetime":
                raise ValueError(f"[tables.{name}] time_column {t.time_column!r} does not hold "
                                 "dates")
            t.personal = personal_columns(t)
            out.tables[name] = t
            out.warnings += notes
        if unknown := set(settings.tables) - set(out.tables):
            raise ValueError(f"[tables] names no such file: {sorted(unknown)}; "
                             f"found {sorted(out.tables)}")
        self._split(settings, out)
        return out

    @staticmethod
    def _split(settings: Settings, out: Tables) -> None:
        if settings.split:
            pair = settings.split["train"], settings.split["test"]
            if absent := set(pair) - set(out.tables):
                raise ValueError(f"[split] names no such table: {sorted(absent)}")
            out.split = pair
            return
        sides: dict[str, list[str]] = {}
        for name in out.tables:
            side = next((SPLIT_NAMES[w] for w in words(name) if w in SPLIT_NAMES), None)
            if side:
                sides.setdefault(side, []).append(name)
        if len(sides.get("train", [])) == 1 and len(sides.get("test", [])) == 1:
            out.split = sides["train"][0], sides["test"][0]
            out.split_guessed = True
