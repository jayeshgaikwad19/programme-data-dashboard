"""Create a SYNTHETIC weekly case-count dataset with deliberate data-quality problems.

The data is made up for practice. It imitates district-level programme data:
weekly case counts with a yearly season, a small trend and noise, plus typical
mistakes found in real programme data (duplicates, missing values, inconsistent
names, impossible negative counts).
"""
import numpy as np
import pandas as pd

DISTRICTS = ["Pune", "Nashik", "Nagpur", "Aurangabad", "Kolhapur", "Solapur"]


def make_clean_series(seed=42, weeks=156):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=weeks, freq="W-MON")
    rows = []
    for i, d in enumerate(DISTRICTS):
        base = rng.integers(40, 120)
        season = 25 * np.sin(2 * np.pi * (np.arange(weeks) - 8 * i) / 52)
        trend = np.linspace(0, rng.integers(5, 25), weeks)
        noise = rng.normal(0, 6, weeks)
        cases = np.maximum(0, base + season + trend + noise).round().astype(int)
        rows.append(pd.DataFrame({"week_start": dates, "district": d, "cases": cases}))
    return pd.concat(rows, ignore_index=True)


def add_problems(df, seed=7):
    rng = np.random.default_rng(seed)
    df = df.copy()
    n = len(df)
    # inconsistent district names
    idx = rng.choice(n, 40, replace=False)
    df.loc[idx, "district"] = df.loc[idx, "district"].str.upper()
    idx = rng.choice(n, 25, replace=False)
    df.loc[idx, "district"] = " " + df.loc[idx, "district"] + " "
    # missing values
    df.loc[rng.choice(n, 30, replace=False), "cases"] = np.nan
    # impossible negative counts
    df.loc[rng.choice(n, 6, replace=False), "cases"] = -rng.integers(1, 20, 6)
    # duplicate rows
    df = pd.concat([df, df.sample(20, random_state=1)], ignore_index=True)
    # dates stored as text in a mixed format
    df["week_start"] = df["week_start"].dt.strftime("%Y-%m-%d")
    mixed = rng.choice(len(df), 15, replace=False)
    df.loc[mixed, "week_start"] = pd.to_datetime(df.loc[mixed, "week_start"]).dt.strftime("%d/%m/%Y")
    return df.sample(frac=1, random_state=3).reset_index(drop=True)


if __name__ == "__main__":
    raw = add_problems(make_clean_series())
    raw.to_csv("raw_data.csv", index=False)
    print(f"Wrote raw_data.csv with {len(raw)} rows")
