"""Train on all labelled data and write both prediction files.

Usage: python predict.py
"""
from pathlib import Path

import pandas as pd

from model import RateModel, is_normal

HERE = Path(__file__).parent
DATA = HERE / "data"


def main():
    train = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])
    loads = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    december = pd.read_csv(DATA / "december_chart_inputs.csv")

    model = RateModel().fit(train)
    print(f"Trained on {is_normal(train).sum():,} of {len(train):,} loads")

    loads["predicted_rate"] = model.predict(loads).round(2)
    out = template[["load_id"]].merge(loads[["load_id", "predicted_rate"]], on="load_id",
                                      how="left", validate="one_to_one")
    out.to_csv(HERE / "validation_predictions.csv", index=False)

    # The chart rows have no coordinates or market_index. Coordinates come from the
    # same cities in training, market_index from that day's median in validation.csv.
    pickup = train.drop_duplicates("pickup").set_index("pickup")
    delivery = train.drop_duplicates("delivery").set_index("delivery")
    chart = december.assign(
        date=pd.to_datetime(december.date),
        pickup_lat=december.pickup.map(pickup.pickup_lat),
        pickup_lon=december.pickup.map(pickup.pickup_lon),
        delivery_lat=december.delivery.map(delivery.delivery_lat),
        delivery_lon=december.delivery.map(delivery.delivery_lon),
    )
    chart["market_index"] = chart.date.map(loads.groupby("date").market_index.median())
    december["predicted_rate"] = model.predict(chart).round(2)
    december.to_csv(HERE / "december_predictions.csv", index=False)
    print(f"Wrote {len(out):,} validation and {len(december)} December predictions")


if __name__ == "__main__":
    main()
