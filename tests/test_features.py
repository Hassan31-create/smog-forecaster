import numpy as np
import pandas as pd

from aqnow.features import make_supervised


def _toy(n=400):
    idx = pd.date_range("2024-01-01", periods=n, freq="h")
    return pd.DataFrame({
        "city": "x",
        "pm2_5": np.arange(n, dtype=float),
        "wind_speed_10m": 2.0, "wind_direction_10m": 90.0, "boundary_layer_height": 500.0,
    }, index=idx)


def test_target_is_future_value():
    X, y = make_supervised(_toy(), horizon=24)
    # pm2_5 == hour index, so y at t must equal pm2_5 at t + 24
    assert (y.values == X["pm2_5"].values + 24).all()


def test_no_feature_peeks_into_future():
    X, _ = make_supervised(_toy(), horizon=24)
    t = X.index[300]
    lag_cols = [c for c in X if c.startswith("pm2_5_")]
    # every lag/rolling feature must be <= the current value (series is increasing)
    assert (X.loc[t, lag_cols].dropna() <= X.loc[t, "pm2_5"]).all()


def test_forecast_features_read_target_hour_from_right_lead_time():
    df = _toy()
    idx = df.index
    # d1 forecast value encodes its own timestamp (hours since start) + 1000
    wxfc = pd.DataFrame({"temperature_2m_d1": np.arange(len(idx)) + 1000.0,
                         "temperature_2m_d2": np.nan, "temperature_2m_d3": np.nan}, index=idx)
    df["temperature_2m"] = 0.0
    X, _ = make_supervised(df, horizon=24, wxfc=wxfc)
    t = X.index[100]
    # on row t, fx_temperature_2m must be the d1 forecast for t+24h
    assert X.loc[t, "fx_temperature_2m"] == 1000 + 100 + 24


def test_last_rows_dropped_when_target_missing():
    df = _toy()
    X, y = make_supervised(df, horizon=72)
    assert len(X) == len(df) - 72 and y.notna().all()
