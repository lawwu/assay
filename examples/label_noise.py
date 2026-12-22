"""How well assay spots wrong labels, on data whose wrong labels are known.

    uv run python examples/label_noise.py       # about a minute

Labels are flipped at random in six kinds of data, several draws each. "Flagged" is how many
draws raised a finding: at 0% flipped, every one is a false alarm. "Right" is the share of the rows
named to check first that really were flipped. `partly luck` has honest labels and an outcome
that chance decides 4% or 25% of the time; from the data alone it cannot be told from label noise.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_digits

from assay import config
from assay.gatherers.tables import Table, make_column
from assay.measures.learning import noise_floor, suspects
from assay.measures.probe import probe


def draw(kind: str, rng: np.random.Generator) -> pd.DataFrame:
    if kind == "digits (real)":
        x, y = load_digits(return_X_y=True)
        return pd.DataFrame(x, columns=[f"p{i}" for i in range(64)]).assign(y=y)
    n = 5000
    df = pd.DataFrame(rng.normal(size=(n, 6)), columns=list("abcdef"))
    push = df["a"] + df["b"] + df["c"]
    risk = {"clear classes": 1 / (1 + np.exp(-8 * push)),
            "overlapping classes": 1 / (1 + np.exp(-1.2 * push)),
            "rare event": 1 / (1 + np.exp(-1.5 * push + 5)),
            "no signal": np.full(n, 0.05),
            "partly luck": np.where(push > 0, 0.75, 0.04)}[kind]
    return df.assign(y=(rng.random(n) < risk).astype(int))


if __name__ == "__main__":
    draws = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    print(f"{'data':<20} {'flipped':>7} {'flagged':>8} {'estimate':>9} {'right':>6}")
    for kind in ("clear classes", "overlapping classes", "digits (real)", "rare event",
                 "no signal", "partly luck"):
        for rate in (0.0, 0.03, 0.1):
            flagged, guess, right = 0, [], []
            for seed in range(draws):
                rng = np.random.default_rng(seed)
                df = draw(kind, rng)
                classes = int(df["y"].max()) + 1
                bad = rng.random(len(df)) < rate
                shift = rng.integers(1, classes, len(df)) * bad
                df["y"] = (df["y"] + shift) % classes
                t = Table("t", Path("t"), df, config.TableConfig(label="y"))
                t.columns = {c: make_column(c, df[c], 100_000) for c in df}
                p = probe(t, config.Settings(Path(".")))
                floor, twice = noise_floor(p)
                flagged += floor - twice > 0
                guess.append(floor)
                rows = p.rows[suspects(p)]
                right.append(bad[rows].mean() if len(rows) else np.nan)
            r = f"{np.nanmean(right):.0%}" if rate and np.isfinite(right).any() else "–"
            print(f"{kind:<20} {rate:>7.0%} {f'{flagged}/{draws}':>8} {np.mean(guess):>9.1%} {r:>6}",
                  flush=True)
