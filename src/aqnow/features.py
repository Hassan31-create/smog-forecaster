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


def make_supervised(df: pd.DataFrame, horizon: int, target: str = TARGET) -> tuple[pd.DataFrame, pd.Series]:
    """X at time t, y = target at t + horizon. Drops rows with missing target."""
    feats = add_features(df, target)
    y = feats[target].shift(-horizon).rename(f"y_t+{horizon}")
    X = feats.drop(columns=[c for c in ["city", "pm2_5_obs"] if c in feats])
    mask = y.notna()
    return X[mask], y[mask]


FEATURE_SOURCE_COLS = AQ_VARS + WEATHER_VARS
