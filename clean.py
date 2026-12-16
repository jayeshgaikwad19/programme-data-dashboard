"""Clean the raw data, run validation checks and write a data audit report."""
import sqlite3

import numpy as np
import pandas as pd


def clean(raw: pd.DataFrame):
    """Return (clean_df, issues) where issues counts every problem found."""
    df = raw.copy()
    issues = {"rows_in": len(df)}

    df["district"] = df["district"].astype(str).str.strip().str.title()
    issues["district_names_fixed"] = int((raw["district"].astype(str) != df["district"]).sum())

    parsed = pd.to_datetime(df["week_start"], format="%Y-%m-%d", errors="coerce")
    alt = pd.to_datetime(df["week_start"], format="%d/%m/%Y", errors="coerce")
    df["week_start"] = parsed.fillna(alt)
    issues["unparseable_dates"] = int(df["week_start"].isna().sum())
    df = df.dropna(subset=["week_start"])

    issues["duplicate_rows"] = int(df.duplicated(["week_start", "district"]).sum())
    df = df.drop_duplicates(["week_start", "district"], keep="first")

    issues["negative_counts"] = int((df["cases"] < 0).sum())
    df.loc[df["cases"] < 0, "cases"] = np.nan  # impossible values become missing

    issues["missing_before_fill"] = int(df["cases"].isna().sum())
    df = df.sort_values(["district", "week_start"])
    df["was_imputed"] = df["cases"].isna()
    df["cases"] = df.groupby("district")["cases"].transform(
        lambda s: s.interpolate(limit_direction="both"))
    df["cases"] = df["cases"].round().astype(int)

    expected = df["district"].nunique() * df["week_start"].nunique()
    issues["completeness_pct"] = round(100 * len(df) / expected, 1)
    issues["rows_out"] = len(df)
    return df.reset_index(drop=True), issues


def write_audit(issues, path="audit_report.md"):
    lines = ["# Data audit report", "",
             f"- Rows in: {issues['rows_in']}",
             f"- Rows out: {issues['rows_out']}",
             f"- District names standardised: {issues['district_names_fixed']}",
             f"- Dates that could not be read: {issues['unparseable_dates']}",
             f"- Duplicate district-week rows removed: {issues['duplicate_rows']}",
             f"- Negative (impossible) counts set to missing: {issues['negative_counts']}",
             f"- Missing values filled by interpolation (within district): {issues['missing_before_fill']}",
             f"- Completeness after cleaning: {issues['completeness_pct']}% of expected district-weeks", "",
             "Imputed rows are flagged in clean_data.csv (column `was_imputed`)."]
    open(path, "w").write("\n".join(lines) + "\n")


def load_sqlite(df, db="programme.db"):
    con = sqlite3.connect(db)
    out = df.copy()
    out["week_start"] = out["week_start"].dt.strftime("%Y-%m-%d")
    out.to_sql("weekly_cases", con, if_exists="replace", index=False)
    con.close()


if __name__ == "__main__":
    raw = pd.read_csv("raw_data.csv")
    df, issues = clean(raw)
    df.to_csv("clean_data.csv", index=False)
    write_audit(issues)
    load_sqlite(df)
    print(issues)
