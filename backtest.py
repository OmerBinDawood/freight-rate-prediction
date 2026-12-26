"""Test modelling choices on months the model has not seen.

Usage: python backtest.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from model import RateModel, is_normal

DATA = Path(__file__).parent / "data"
FOLDS = [(6, (7, 8)), (8, (9, 10)), (9, (10,))]  # (last training month, test months)
OPTIONS = {
    "final model": {},
    "no trend": dict(trend=False),
    "trees only": dict(line=False, trend=False),
    "trees only + quote_signal": dict(line=False, trend=False, use_quote=True),
    "final + quote_signal": dict(use_quote=True),
    "final, odd labels kept": dict(clean_labels=False),
    "final, negative weight = missing": dict(negative_weight="missing"),
}


def main():
    d = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])
    month = d.date.dt.month
    rows = []
    for last, months in FOLDS:
        train, test = d[month <= last], d[month.isin(months)]
        ok = is_normal(test).values
        actual = test.posted_rate.values
        for name, options in OPTIONS.items():
            model = RateModel(**options).fit(train)
            error = model.predict(test) - actual
            rows.append({
                "train to": last, "test": "-".join(map(str, months)), "option": name,
                "MAE all": np.abs(error).mean(), "MAE normal": np.abs(error[ok]).mean(),
                "MAPE normal %": 100 * (np.abs(error) / actual)[ok].mean(),
                "bias normal": error[ok].mean(),
                "trend/yr %": 100 * (np.exp(model.coef_[-1]) - 1) if model.trend else np.nan,
            })
    result = pd.DataFrame(rows).round(2)
    result.to_csv(Path(__file__).parent / "backtest_results.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
