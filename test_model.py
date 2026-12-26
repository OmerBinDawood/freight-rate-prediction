import numpy as np
import pandas as pd
import pytest

from model import RateModel, is_normal


def make_loads(n=3000, trend=0.10, seed=0):
    """Made-up loads whose true price rises by `trend` (log scale) over a year."""
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({
        "date": pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 360, n), "D"),
        "distance": rng.uniform(100, 2500, n),
        "weight": rng.uniform(10_000, 45_000, n),
        "market_index": rng.normal(1, 0.1, n),
        "pickup_lat": rng.uniform(28, 44, n), "pickup_lon": rng.uniform(-120, -70, n),
        "delivery_lat": rng.uniform(28, 44, n), "delivery_lon": rng.uniform(-120, -70, n),
        "equipment": rng.choice(["Dry Van", "Reefer", "Flatbed"], n),
    })
    log_rate = 0.7 + trend * d.date.dt.dayofyear / 365 + 0.1 * (d.market_index - 1)
    d["posted_rate"] = np.exp(log_rate + rng.normal(0, 0.01, n)) * d.distance
    return d


@pytest.fixture(scope="module")
def loads():
    return make_loads()


@pytest.fixture(scope="module")
def model(loads):
    return RateModel().fit(loads)


def test_follows_a_trend_past_the_training_dates(loads):
    past, future = loads[loads.date < "2025-10-01"], loads[loads.date >= "2025-11-01"]
    error = RateModel().fit(past).predict(future) / future.posted_rate - 1
    assert abs(error.mean()) < 0.01


def test_weight_sign_does_not_change_the_price(loads, model):
    flipped = loads.assign(weight=-loads.weight)
    np.testing.assert_allclose(model.predict(loads), model.predict(flipped))


def test_missing_values_still_get_a_price(loads, model):
    gaps = loads.copy()
    gaps.loc[gaps.index[:50], ["weight", "market_index"]] = np.nan
    price = model.predict(gaps)
    assert np.isfinite(price).all() and (price > 0).all()


def test_odd_prices_are_ignored_in_training(loads, model):
    odd = loads.head(30).assign(posted_rate=lambda x: x.distance * 12)
    assert not is_normal(odd).any()
    again = RateModel().fit(pd.concat([loads, odd]))
    np.testing.assert_allclose(model.predict(loads), again.predict(loads))
