"""Forecast the last 12 weeks per district and compare with simple baselines.

Models: seasonal naive (same week last year), last value (naive) and Holt-Winters.
Metrics: RMSE and MAPE on the 12 held-out weeks.
"""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

HORIZON = 12
SEASON = 52


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def mape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean(np.abs((y - p) / np.maximum(y, 1))) * 100)


def forecast_district(series: pd.Series):
    train, test = series.iloc[:-HORIZON], series.iloc[-HORIZON:]
    preds = {}
    preds["last_value"] = np.repeat(train.iloc[-1], HORIZON)
    preds["seasonal_naive"] = train.iloc[-SEASON:-SEASON + HORIZON].to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(train.to_numpy(float), trend="add", seasonal="add",
                                     seasonal_periods=SEASON).fit()
    preds["holt_winters"] = model.forecast(HORIZON)
    return test, preds


def run(df: pd.DataFrame):
    metric_rows, fc_rows = [], []
    for district, g in df.sort_values("week_start").groupby("district"):
        s = g.set_index("week_start")["cases"]
        test, preds = forecast_district(s)
        for name, p in preds.items():
            metric_rows.append({"district": district, "model": name,
                                "RMSE": rmse(test, p), "MAPE_pct": mape(test, p)})
            for d, a, f in zip(test.index, test.to_numpy(), np.asarray(p)):
                fc_rows.append({"district": district, "model": name, "week_start": d,
                                "actual": a, "forecast": float(f)})
    return pd.DataFrame(metric_rows), pd.DataFrame(fc_rows)


if __name__ == "__main__":
    df = pd.read_csv("clean_data.csv", parse_dates=["week_start"])
    metrics, fc = run(df)
    metrics.round(2).to_csv("metrics.csv", index=False)
    fc.to_csv("forecasts.csv", index=False)
    summary = metrics.groupby("model")[["RMSE", "MAPE_pct"]].mean().round(2)
    print(summary)
