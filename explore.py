"""Data checks behind the report: odd prices, bad weights, new cities, quote_signal.

Usage: python explore.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from model import RateModel, is_normal, rate_per_mile

DATA = Path(__file__).parent / "data"


def straight_line_miles(d):
    a, b, c, e = (np.radians(d[k]) for k in
                  ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"))
    h = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((e - b) / 2) ** 2
    return 2 * 3958.8 * np.arcsin(np.sqrt(h))


def rank_correlation_by_month(x, y, date):
    pairs = pd.DataFrame({"x": x, "y": y}).rank().groupby(date.dt.month)
    return pairs.apply(lambda g: g.x.rank().corr(g.y.rank())).round(2).to_dict()


def main():
    train = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])
    loads = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])
    odd = ~is_normal(train)
    print(f"Odd prices: {odd.sum()}, median rate per mile {rate_per_mile(train).median():.2f}")
    for name, d in (("training", train), ("prediction", loads)):
        print(f"{name}: negative weight {(d.weight < 0).sum()}, missing weight {d.weight.isna().sum()}, "
              f"missing market_index {d.market_index.isna().sum()}, "
              f"distance over 1.6x straight line {(d.distance / straight_line_miles(d) > 1.6).sum()}")
    new = set(loads.pickup) - set(train.pickup)
    print(f"New cities: {sorted(new)}, loads {(loads.pickup.isin(new) | loads.delivery.isin(new)).sum()}")

    print("quote_signal vs rate per mile:",
          rank_correlation_by_month(train.quote_signal, rate_per_mile(train), train.date))
    trees = RateModel(line=False, trend=False).fit(train)
    print("quote_signal vs modelled rate, Nov-Dec:",
          rank_correlation_by_month(loads.quote_signal, trees.predict(loads) / loads.distance, loads.date))

    # Can the odd prices be spotted from the other columns? 0.5 means guessing.
    columns = ["distance", "weight", "market_index", "quote_signal", "pickup_lat",
               "pickup_lon", "delivery_lat", "delivery_lon"]
    early = train.date.dt.month <= 8
    spotter = HistGradientBoostingClassifier(max_iter=100, random_state=0)
    spotter.fit(train.loc[early, columns], odd[early])
    score = roc_auc_score(odd[~early], spotter.predict_proba(train.loc[~early, columns])[:, 1])
    print(f"Spotting odd prices: AUC {score:.2f}")


if __name__ == "__main__":
    main()
