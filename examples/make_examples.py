"""Make data with a planted problem for every check, each with a clean twin.

`shop` is about records: keys, spellings, dates, references. `factory` is about learning from
them: wrong labels, leaks, shift, signal.

    uv run python examples/make_examples.py          # writes into examples/

The clean one is not trivially clean. It has things that look like problems and are not: a
long-tailed amount, a column that is rightly sparse, numbered zones one character apart,
negative temperatures, and identical readings at different times.
"""

from __future__ import annotations

import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

# Every problem planted in shop_messy: audit id -> where a finding must appear.
PLANTED: dict[str, tuple[str, str]] = {
    "missing-values": ("customers", "segment"),
    "hidden-missing": ("orders", "discount_pct"),
    "time-gaps": ("orders", "ordered_at"),
    "key-unique": ("orders", "order_id"),
    "duplicate-rows": ("orders", ""),
    "near-duplicate-rows": ("orders", ""),
    "references-resolve": ("orders", "customer_id"),
    "category-variants": ("orders", "region"),
    "mixed-types": ("orders", "quantity"),
    "freshness": ("orders", "ordered_at"),
    "future-dates": ("orders", "ordered_at"),
    "readable-file": ("orders", ""),
    "impossible-values": ("customers", "age"),
    "outliers": ("orders", "parcel_weight"),
    "label-conflicts": ("orders", "returned"),
    "label-copies": ("orders", "refund_issued"),
    "class-balance": ("orders", "returned"),
    "thin-groups": ("orders", "region"),
    "redundant-columns": ("orders", "amount + amount_cents"),
    "constant-columns": ("orders", "currency"),
    "split-row-overlap": ("orders", ""),
    "split-entity-overlap": ("orders", "customer_id"),
    "split-time-order": ("orders", "ordered_at"),
    "personal-data": ("customers", "email"),
}
# And in factory_messy.
PLANTED_ML: dict[str, tuple[str, str]] = {
    "missing-labels": ("parts", "defect"),
    "likely-label-errors": ("parts", "defect"),
    "one-column-answers": ("parts", "rework_minutes"),
    "label-order": ("parts", ""),
    "split-shift": ("parts", "temperature"),
    "split-told-apart": ("parts", ""),
    "split-unseen-values": ("parts", "supplier"),
    "drift-over-time": ("parts", "humidity"),
    "test-size": ("parts", "defect"),
    "weak-groups": ("parts", "line"),
    "learnable": ("quotes", "won"),
    "enough-rows": ("scans", "grade"),
}
# Audits about the folder rather than a table; shop_messy has no documentation at all.
PLANTED_DOCS = ["doc-description", "doc-owner", "doc-license", "doc-source", "doc-version",
                "doc-dictionary"]

REGIONS = ["West", "South", "Northeast", "Midwest"]


def _customers(rng: np.random.Generator, n: int) -> pd.DataFrame:
    return pd.DataFrame({
        "customer_id": np.arange(1, n + 1) + 40_000,
        "age": np.clip(rng.normal(44, 14, n), 18, 95).astype(int),
        "zone": rng.choice(["Zone 1", "Zone 2", "Zone 3"], n),
        "segment": rng.choice(["home", "business", "school"], n, p=[0.6, 0.3, 0.1]),
    })


def _orders(rng: np.random.Generator, customers: pd.DataFrame, n: int, today: date,
            positive: float) -> pd.DataFrame:
    """Orders over the 300 days up to yesterday. The later customers order only in the last 60
    days, so a split by time is also a split by customer."""
    ids = customers["customer_id"].to_numpy()
    cut = int(len(ids) * 0.8)
    late = rng.random(n) < 0.2
    start = datetime.combine(today, datetime.min.time()) - timedelta(days=300)
    offset = np.where(late, rng.uniform(240, 300, n), rng.uniform(0, 240, n))
    weight = rng.lognormal(0.3, 0.6, n).round(3)
    quantity = rng.geometric(0.4, n).clip(max=20)
    df = pd.DataFrame({
        "customer_id": np.where(late, rng.choice(ids[cut:], n), rng.choice(ids[:cut], n)),
        "ordered_at": [start + timedelta(minutes=int(d * 1440)) for d in offset],
        "region": rng.choice(REGIONS, n, p=[0.4, 0.3, 0.2, 0.1]),
        "channel": rng.choice(["web", "store", "phone"], n, p=[0.6, 0.3, 0.1]),
        "quantity": quantity,
        "amount": (quantity * rng.lognormal(3.2, 0.9, n)).round(2),
        "discount_pct": rng.choice([0, 5, 10, 15, 20, 25], n, p=[0.6, 0.1, 0.1, 0.1, 0.05, 0.05]),
        "parcel_weight": weight,
        "low_temp_c": rng.normal(6, 8, n).round(1),
        "fold": np.where(late, "test", "train"),
    }).sort_values("ordered_at", ignore_index=True)
    risk = df["amount"].rank(pct=True) + rng.normal(0, 0.4, n)
    df["returned"] = np.where(risk > np.quantile(risk, 1 - positive), "yes", "no")
    df["gift_note"] = pd.Series(rng.choice(["thanks", "enjoy"], n)).mask(rng.random(n) < 0.03)
    df.insert(0, "order_id", np.arange(n) + 700_001)
    return df


CLEAN_README = """\
# Shop orders

Every order placed with a small online shop over 300 days, one row per order, with the
customers who placed them. Made to study which orders come back.

- Owner: Example Data Team
- License: CC0 1.0
- Source: generated by examples/make_examples.py; no real person or shop is described
- Version: 1.0

The column meanings are in [data_dictionary.csv](data_dictionary.csv).
"""
DICTIONARY = {
    "order_id": "Unique number of the order", "customer_id": "Who ordered; joins to customers",
    "ordered_at": "When the order was placed, UTC", "region": "Sales region shipped to",
    "channel": "How the order was placed", "quantity": "Items in the order",
    "amount": "Order total in US dollars", "discount_pct": "Percent taken off the list price",
    "parcel_weight": "Shipped weight in kilograms", "low_temp_c": "Low temperature that day, C",
    "fold": "Side of the split: train or test", "returned": "Whether any item came back",
    "gift_note": "Printed note, empty when none was asked for", "age": "Age in years",
    "zone": "Delivery zone", "segment": "Kind of customer",
}
TOML = """\
[tables.orders]
key = ["order_id"]
time_column = "ordered_at"
max_age_days = 30
label = "returned"
split = "fold"
entity = ["customer_id"]
groups = ["region"]
ranges = { quantity = [1, 100] }

[tables.customers]
key = ["customer_id"]

[[references]]
table = "orders"
columns = ["customer_id"]
to_table = "customers"
to_columns = ["customer_id"]

[budget]
min = { uniqueness = 0.95, consistency = 0.95, validity = 0.95, labels = 0.9, leakage = 0.9 }
audits = { "key-unique" = "error", "references-resolve" = "error", "outliers" = "warn" }
"""


def clean(root: Path, today: date, n: int = 12_000, seed: int = 7) -> None:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    customers = _customers(rng, 1500)
    _orders(rng, customers, n, today, 0.25).to_csv(root / "orders.csv", index=False)
    customers.to_csv(root / "customers.csv", index=False)
    (root / "README.md").write_text(CLEAN_README)
    pd.DataFrame(DICTIONARY.items(), columns=["column", "description"]).to_csv(
        root / "data_dictionary.csv", index=False)
    (root / "assay.toml").write_text(TOML)


def messy(root: Path, today: date, n: int = 12_000) -> None:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    customers = _customers(rng, 1500)
    customers.loc[rng.random(1500) < 0.62, "segment"] = None
    customers.loc[[10, 500], "age"] = [230, -4]
    customers["email"] = [f"person{i}@example.com" for i in customers["customer_id"]]
    # The feed stopped 200 days ago.
    o = _orders(rng, customers, n, today - timedelta(days=200), 0.02)
    gap = o["ordered_at"].min().normalize() + timedelta(days=100)
    o = o[(o["ordered_at"] < gap) | (o["ordered_at"] >= gap + timedelta(days=6))]
    o = o.reset_index(drop=True)
    n = len(o)
    o["fold"] = np.where(rng.random(n) < 0.2, "test", "train")  # ignores customers and time
    o["currency"] = "USD"

    def some(k: int) -> np.ndarray:
        return rng.choice(n, k, replace=False)

    o.loc[some(6), "region"] = "Guam"
    o.loc[some(90), "region"] = "west "
    o.loc[some(12), "region"] = "Northeats"
    o.loc[some(80), "customer_id"] = rng.integers(90_000, 99_000, 80)
    o.loc[some(8), "parcel_weight"] *= 1000  # grams typed as kilograms
    o.loc[some(5), "ordered_at"] = pd.Timestamp(today) + timedelta(days=400)
    o.loc[some(240), "discount_pct"] = -999
    o["amount_cents"] = (o["amount"] * 100).round().astype(int)
    o["refund_issued"] = np.where(o["returned"] == "yes", "Y", "N")

    twins = o.loc[some(120)].copy()  # the same order under a new id
    slips = o.loc[some(90)].copy()  # the same order with one field changed
    slips["parcel_weight"] = (slips["parcel_weight"] + 0.5).round(3)
    flips = o.loc[some(150)].copy()  # the same order with the other answer
    flips["returned"] = np.where(flips["returned"] == "yes", "no", "yes")
    flips["refund_issued"] = np.where(flips["returned"] == "yes", "Y", "N")
    for part in (twins, slips, flips):
        part["fold"] = np.where(rng.random(len(part)) < 0.2, "test", "train")
        part["order_id"] = rng.choice(np.arange(800_000, 900_000), len(part), replace=False)
    repeated_key = o.loc[some(40)].copy()
    repeated_key["order_id"] = o.loc[some(40), "order_id"].to_numpy()
    o = pd.concat([o, twins, slips, flips, repeated_key, o.loc[some(150)]], ignore_index=True)

    text = o.astype({"quantity": "object"})
    text["ordered_at"] = o["ordered_at"].dt.strftime("%Y-%m-%d %H:%M:%S")
    odd = rng.choice(len(o), 60, replace=False)
    text.loc[odd, "ordered_at"] = o.loc[odd, "ordered_at"].dt.strftime("%m/%d/%Y")
    text.loc[rng.choice(len(o), 25, replace=False), "quantity"] = "two"
    lines = text.to_csv(index=False).splitlines()
    for i in (900, 2500, 7000):
        lines[i] += ",stray,fields"
    (root / "orders.csv").write_text("\n".join(lines) + "\n")
    customers.to_csv(root / "customers.csv", index=False)
    (root / "assay.toml").write_text(TOML)


FACTORY_README = """\
# Factory parts

One row per machined part, with the readings taken while it was made and whether it failed
inspection. Made to study which parts fail.

- Owner: Example Data Team
- License: CC0 1.0
- Source: generated by examples/make_examples.py; no real factory is described
- Version: 1.0

| Column | Description |
| --- | --- |
| part_id | Unique number of the part |
| made_at | When it was made, UTC |
| line | Production line |
| supplier | Who supplied the blank |
| temperature | Spindle temperature in Celsius |
| pressure | Clamp pressure in bar |
| vibration | Vibration in mm/s |
| humidity | Relative humidity in the hall, percent |
| fold | Side of the split: train or test |
| defect | Whether it failed inspection |
"""
FACTORY_TOML = """\
[tables.parts]
key = ["part_id"]
time_column = "made_at"
label = "defect"
split = "fold"
groups = ["line"]
"""


def _parts(rng: np.random.Generator, today: date, n: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Parts, and the chance that each is defective. Rows are in no particular order."""
    start = datetime.combine(today, datetime.min.time()) - timedelta(days=200)
    df = pd.DataFrame({
        "part_id": rng.permutation(n) + 10_000,
        "made_at": [start + timedelta(minutes=int(m)) for m in rng.uniform(0, 199 * 1440, n)],
        "line": rng.choice(["A", "B", "C"], n, p=[0.45, 0.35, 0.2]),
        "supplier": rng.choice(["Acorn", "Birch", "Cedar"], n),
        "temperature": rng.normal(60, 6, n).round(2),
        "pressure": rng.normal(8, 1.2, n).round(3),
        "vibration": rng.gamma(4, 0.5, n).round(3),
        "humidity": rng.normal(45, 8, n).round(1),
    })
    df["fold"] = np.where(df["made_at"] > df["made_at"].quantile(0.8), "test", "train")
    push = (df["temperature"] - 60) / 6 - (df["pressure"] - 8) / 1.2 + (df["vibration"] - 2)
    return df, (1 / (1 + np.exp(-(3.5 * push - 2)))).to_numpy(copy=True)


def factory_clean(root: Path, today: date, n: int = 12_000, seed: int = 5) -> None:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    df, risk = _parts(rng, today, n)
    df["defect"] = np.where(rng.random(n) < risk, "yes", "no")
    df.to_csv(root / "parts.csv", index=False)
    (root / "README.md").write_text(FACTORY_README)
    (root / "assay.toml").write_text(FACTORY_TOML)


def factory_messy(root: Path, today: date, n: int = 9_000) -> pd.DataFrame:
    """Writes the folder and returns the parts with `mislabeled` saying which labels are wrong."""
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(23)
    df, risk = _parts(rng, today, n)
    broken = (df["line"] == "C").to_numpy()
    risk[broken] = rng.permutation(risk[broken])  # line C's sensors read some other part
    bad = rng.random(n) < risk
    df["mislabeled"] = rng.random(n) < 0.08
    bad ^= df["mislabeled"].to_numpy()
    df["defect"] = np.where(bad, "yes", "no")

    late = (df["made_at"] > df["made_at"].quantile(0.8)).to_numpy()
    df.loc[late, "humidity"] += 9  # the hall's air conditioning failed
    df["fold"] = "train"
    held = rng.choice(np.flatnonzero(~bad | (rng.random(n) < 0.1)), 500, replace=False)
    df.loc[held, "fold"] = "test"
    df.loc[held, "temperature"] += 5  # held-out parts came from a summer batch
    df.loc[rng.choice(held, 60, replace=False), "supplier"] = "Dogwood"
    minutes = rng.gamma(3, 10, n).round()
    df["rework_minutes"] = np.where(bad ^ (rng.random(n) < 0.02), minutes, np.nan)
    df.loc[rng.choice(n, 300, replace=False), "defect"] = None
    # Half sorted by the answer, as when two exports are pasted together.
    first = rng.random(n) < np.where(bad, 0.85, 0.3)
    df = pd.concat([df[first], df[~first]], ignore_index=True)
    df.drop(columns="mislabeled").to_csv(root / "parts.csv", index=False)

    m = 2_000
    pd.DataFrame({
        "quote_id": np.arange(m), "price": rng.lognormal(5, 1, m).round(2),
        "days": rng.integers(1, 90, m), "region": rng.choice(REGIONS, m),
        "won": rng.choice(["yes", "no"], m, p=[0.3, 0.7]),
    }).to_csv(root / "quotes.csv", index=False)

    m = 360
    x = rng.normal(size=(m, 8))
    total = x.sum(axis=1) + rng.normal(0, 0.3, m)
    scans = pd.DataFrame(x.round(4), columns=[f"band_{i}" for i in range(1, 9)])
    scans["grade"] = np.where(total > 0, "high", "low")
    scans.to_csv(root / "scans.csv", index=False)
    (root / "assay.toml").write_text(FACTORY_TOML + """
[tables.quotes]
label = "won"

[tables.scans]
label = "grade"
""")
    return df


if __name__ == "__main__":
    here = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
    clean(here / "shop_clean", date.today())
    messy(here / "shop_messy", date.today())
    factory_clean(here / "factory_clean", date.today())
    factory_messy(here / "factory_messy", date.today())
    print(f"wrote shop_clean, shop_messy, factory_clean and factory_messy in {here}")
