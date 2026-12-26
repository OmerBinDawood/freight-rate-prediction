"""Checks beyond the main backtest: quote_signal, new cities, error by load type,
price ranges, and what happens if rates stop rising after October.

Usage: python extra_checks.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from model import RateModel, is_normal

DATA = Path(__file__).parent / "data"


def mae(model, test):
    test = test[is_normal(test)]
    return np.abs(model.predict(test) - test.posted_rate).mean()


def main():
    d = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])
    month = d.date.dt.month

    train, test = d[month <= 7], d[month == 8]
    for quote in (False, True):
        model = RateModel(use_quote=quote).fit(train)
        print(f"August, quote_signal={quote}: MAE {mae(model, test):.1f}")

    # Hide 8 cities from training, then price October loads that touch them.
    cities = np.sort(d.pickup.unique())
    train, test = d[month <= 9], d[month == 10]
    full = RateModel().fit(train)
    for seed in range(3):
        hidden = np.random.default_rng(seed).choice(cities, 8, replace=False)
        touches = lambda x: x.pickup.isin(hidden) | x.delivery.isin(hidden)
        part = test[touches(test)]
        model = RateModel().fit(train[~touches(train)])
        print(f"8 hidden cities (seed {seed}): MAE {mae(model, part):.1f}, "
              f"same loads with cities known {mae(full, part):.1f}")

    # Error by load type, October only.
    october = test[is_normal(test)].copy()
    october["predicted"] = full.predict(october)
    october["error"] = (october.predicted - october.posted_rate).abs()
    october["error_pct"] = 100 * october.error / october.posted_rate
    october["miles"] = pd.cut(october.distance, [0, 250, 500, 1000, 2000, 4000])
    for column in ("equipment", "miles"):
        print(october.groupby(column, observed=True)[["error", "error_pct"]].mean().round(1))

    # Price range: take the spread of errors in September, check it on October.
    september = d[(month == 9) & is_normal(d)]
    ratio = september.posted_rate / RateModel().fit(d[month <= 8]).predict(september)
    low, high = ratio.quantile([0.05, 0.95])
    inside = october.posted_rate.between(october.predicted * low, october.predicted * high)
    print(f"90% range is x{low:.3f} to x{high:.3f} of the prediction, "
          f"covers {100 * inside.mean():.1f}% of normal October loads")

    # If rates stop rising after October 31, how far off are the predictions?
    loads = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])
    final = RateModel().fit(d)
    rise = np.exp(final.coef_[-1] * (loads.date.dt.dayofyear - 304) / 365) - 1
    for name, part in rise.groupby(loads.date.dt.month):
        print(f"Month {name}: {100 * part.mean():.2f}% of the price comes from the trend after October")


if __name__ == "__main__":
    main()
