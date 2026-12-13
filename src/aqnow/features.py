"""Feature engineering.

Rule that keeps this honest: every feature for a forecast issued at time t
uses only information available at time t. The target is PM2.5 at t + h.
(Using *observed* weather at t + h would leak the future; adding real
weather *forecasts* is a later improvement.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import AQ_VARS, TARGET, WEATHER_VARS

LAGS = [1, 2, 3, 6, 12, 24, 48, 72, 168]
WINDOWS = [6, 24, 72, 168]


def add_features(df: pd.DataFrame, target: str = TARGET) -> pd.DataFrame:
    """Per-city time features, lags and rolling stats. Expects an hourly DatetimeIndex."""
    out = df.copy()
    idx = out.index

    # Calendar (cyclical encodings so 23h is close to 0h, Dec close to Jan)
    out["hour_sin"], out["hour_cos"] = np.sin(2 * np.pi * idx.hour / 24), np.cos(2 * np.pi * idx.hour / 24)
    doy = idx.day_of_year
    out["doy_sin"], out["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    out["dow"] = idx.day_of_week
    # Oct-Nov = crop-residue burning season in Punjab
    out["burn_season"] = idx.month.isin([10, 11]).astype(int)

    # Wind as vector components (direction 359 deg ~ 1 deg)
    if "wind_direction_10m" in out:
        rad = np.deg2rad(out["wind_direction_10m"])
        out["wind_u"] = -out["wind_speed_10m"] * np.sin(rad)
        out["wind_v"] = -out["wind_speed_10m"] * np.cos(rad)
        out = out.drop(columns="wind_direction_10m")

    # Stagnation proxy: shallow boundary layer + weak wind traps pollution
    if {"boundary_layer_height", "wind_speed_10m"} <= set(out.columns):
        out["ventilation"] = out["boundary_layer_height"] * out["wind_speed_10m"]

    y = out[target]
    for lag in LAGS:
        out[f"{target}_lag{lag}"] = y.shift(lag)
    for w in WINDOWS:
        out[f"{target}_mean{w}"] = y.rolling(w, min_periods=w // 2).mean()
        out[f"{target}_max{w}"] = y.rolling(w, min_periods=w // 2).max()
    out[f"{target}_diff24"] = y - y.shift(24)
    return out


def add_forecast_features(feats: pd.DataFrame, wxfc: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Weather forecast for the *target* hour, as it was known at issue time t.

    wxfc has columns f'{var}_d{N}': the forecast for that hour made ~N days earlier.
    For a forecast issued at t for t+h, the right column is N = h // 24, read at t+h.
    These features are NaN before the archive starts (LightGBM handles that).
    """
    from .config import FC_VARS

    n = max(1, horizon // 24)
    fc = wxfc.reindex(feats.index.union(feats.index + pd.Timedelta(hours=horizon)))
    cols = {v: fc[f"{v}_d{n}"] for v in FC_VARS if f"{v}_d{n}" in fc}
    if "wind_direction_10m" in cols:
        rad = np.deg2rad(cols.pop("wind_direction_10m"))
        cols["wind_u"] = -cols["wind_speed_10m"] * np.sin(rad)
        cols["wind_v"] = -cols["wind_speed_10m"] * np.cos(rad)

    out = feats.copy()
    def at_target(s: pd.Series) -> pd.Series:
        """Value of s at t + horizon, placed on row t."""
        return s.shift(-horizon, freq="h").reindex(feats.index)

    for name, s in cols.items():
        window = s.rolling(24, min_periods=12)
        out[f"fx_{name}"] = at_target(s)
        # 24h leading up to the target hour; rain is summed, everything else averaged
        out[f"fx_{name}_24h"] = at_target(window.sum() if name == "precipitation" else window.mean())
    if "fx_temperature_2m" in out:
        out["fx_temp_change"] = out["fx_temperature_2m"] - out["temperature_2m"]
    if "fx_wind_speed_10m_24h" in out:
        out["fx_wind_change"] = out["fx_wind_speed_10m_24h"] - out["wind_speed_10m"].rolling(24, min_periods=12).mean()
    return out


def make_supervised(df: pd.DataFrame, horizon: int, target: str = TARGET,
                    wxfc: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """X at time t, y = target at t + horizon. Drops rows with missing target."""
    feats = add_features(df, target)
    if wxfc is not None:
        feats = add_forecast_features(feats, wxfc, horizon)
    y = feats[target].shift(-horizon).rename(f"y_t+{horizon}")
    X = feats.drop(columns=[c for c in ["city", "pm2_5_obs"] if c in feats])
    mask = y.notna()
    return X[mask], y[mask]


FEATURE_SOURCE_COLS = AQ_VARS + WEATHER_VARS
