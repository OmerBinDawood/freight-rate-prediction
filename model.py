"""Freight rate model: a straight line for price level over time, trees for the rest."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

NORMAL_RATE = (1.0, 5.0)  # dollars per mile; labels outside this look corrupted


def rate_per_mile(d):
    return d.posted_rate / d.distance


def is_normal(d):
    return rate_per_mile(d).between(*NORMAL_RATE)


class RateModel:
    """Predicts log(rate per mile), then converts back to dollars.

    Trees can't predict beyond the levels they were trained on, and the loads to
    price are all later than the training data. So market level and the yearly
    trend sit in a linear part, and trees learn what the line misses.
    """

    def __init__(self, line=True, trend=True, use_quote=False, clean_labels=True,
                 negative_weight="absolute"):
        self.line, self.trend, self.use_quote = line, trend, use_quote
        self.clean_labels, self.negative_weight = clean_labels, negative_weight

    def _features(self, d):
        weight = d.weight.abs() if self.negative_weight == "absolute" else d.weight.where(d.weight > 0)
        daily_market = d.groupby("date").market_index.transform("median")
        x = pd.DataFrame({
            "log_distance": np.log(d.distance),
            "weight": weight.fillna(self.median_weight_),
            "market_index": d.market_index.fillna(daily_market),
            "pickup_lat": d.pickup_lat, "pickup_lon": d.pickup_lon,
            "delivery_lat": d.delivery_lat, "delivery_lon": d.delivery_lon,
            "weekday": d.date.dt.dayofweek,
            "reefer": (d.equipment == "Reefer").astype(int),
            "flatbed": (d.equipment == "Flatbed").astype(int),
        })
        if self.use_quote:
            x["quote_signal"] = d.quote_signal
        return x

    def _line_inputs(self, x, d):
        cols = [np.ones(len(x)), x.market_index, x.log_distance, x.log_distance ** 2,
                x.reefer, x.flatbed]
        if self.trend:
            cols.append(d.date.dt.dayofyear / 365)
        return np.column_stack(cols)

    def _tree_inputs(self, x):
        return x.drop(columns="market_index") if self.line else x

    def fit(self, d):
        if self.clean_labels:
            d = d[is_normal(d)]
        self.median_weight_ = d.weight.abs().median()
        x, y = self._features(d), np.log(rate_per_mile(d)).values
        level = 0
        if self.line:
            inputs = self._line_inputs(x, d)
            self.coef_, *_ = np.linalg.lstsq(inputs, y, rcond=None)
            level = inputs @ self.coef_
        self.trees_ = HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.06, random_state=0)
        self.trees_.fit(self._tree_inputs(x), y - level)
        return self

    def predict(self, d):
        x = self._features(d)
        level = self._line_inputs(x, d) @ self.coef_ if self.line else 0
        return np.exp(level + self.trees_.predict(self._tree_inputs(x))) * d.distance.values
