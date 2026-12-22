"""Time an audit on a made-up table: uv run python examples/bench.py [rows] [folder]"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from assay import config, runner


def make(n: int) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    at = pd.Series(np.datetime64("2025-01-01", "s") + rng.integers(0, 30_000_000, n))
    return pd.DataFrame({
        "event_id": np.arange(n), "user_id": rng.integers(0, n // 20, n),
        "at": at.dt.strftime("%Y-%m-%d %H:%M:%S"),
        "session": [f"s{v:09d}" for v in rng.integers(0, n, n)],
        "country": rng.choice([f"country {chr(65 + i)}" for i in range(26)], n),
        "device": rng.choice(["phone", "laptop", "tablet"], n),
        **{f"x{i}": rng.normal(size=n) for i in range(8)},
        **{f"k{i}": rng.integers(0, 50, n) for i in range(4)},
        "fold": rng.choice(["train", "test"], n, p=[0.8, 0.2]),
        "label": rng.choice(["yes", "no"], n)})


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
    frame = make(n)
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("big.csv", "big.parquet"):
            path = Path(tmp) / name
            if name.endswith("csv"):
                frame.to_csv(path, index=False)
            else:
                frame.to_parquet(path)
            s = config.load(path)
            s.tables["big"] = config.TableConfig(label="label", split="fold",
                                                 entity=["user_id"])
            r = runner.run(s)
            top = sorted(((v, k) for k, v in r["timing"].items() if k != "total"), reverse=True)
            print(f"{name}: {len(frame):,} rows x {frame.shape[1]} columns, "
                  f"{r['timing']['total']:.1f}s; slowest: "
                  + ", ".join(f"{k} {v:.1f}s" for v, k in top[:6]))
