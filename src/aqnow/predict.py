"""Live inference: pull the last 10 days of data and forecast PM2.5 24/48/72h ahead.

Recent weather comes from the Open-Meteo *forecast* API (the ERA5 archive used for
training lags ~5 days). Same variables, slightly different source: a known,
documented train/serve gap.
"""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import joblib
import pandas as pd

from .config import AQ_VARS, CITIES, FC_VARS, HORIZONS, MODELS, TARGET, WEATHER_VARS
from .features import add_features, add_forecast_features
from .ingest import AQ_URL, _get

WX_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# US EPA PM2.5 AQI categories (2024 revision), 24h-average breakpoints in ug/m3
AQI_BANDS = [
    (9.0, "Good"),
    (35.4, "Moderate"),
    (55.4, "Unhealthy for sensitive groups"),
    (125.4, "Unhealthy"),
    (225.4, "Very unhealthy"),
    (float("inf"), "Hazardous"),
]


def aqi_category(pm25: float) -> str:
    return next(label for limit, label in AQI_BANDS if pm25 <= limit)


def _hourly(url: str, variables: list[str], city: str) -> pd.DataFrame:
    c = CITIES[city]
    js = _get(url, {
        "latitude": c["lat"], "longitude": c["lon"], "hourly": ",".join(variables),
        "past_days": 10, "forecast_days": 4, "timezone": c["tz"],
    })
    df = pd.DataFrame(js["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time")


def fetch_recent(city: str) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Returns (history up to now, CAMS's own PM2.5 forecast after now, weather forecast table).

    The weather table mimics the training-time archive: column f'{var}_d{N}' holds
    the *latest* forecast, which is what a forecaster issuing now would see.
    """
    aq = _hourly(AQ_URL, AQ_VARS, city)
    wx = _hourly(WX_FORECAST_URL, sorted(set(WEATHER_VARS) | set(FC_VARS)), city)
    df = aq.join(wx, how="inner").asfreq("h")
    now = pd.Timestamp(datetime.now(ZoneInfo(CITIES[city]["tz"])).replace(tzinfo=None)).floor("h")
    history = df[df.index <= now].ffill(limit=3)
    cams_future = df.loc[df.index > now, TARGET]
    wxfc = pd.DataFrame({f"{v}_d{n}": wx[v] for n in (1, 2, 3) for v in FC_VARS}, index=wx.index)
    return history, cams_future, wxfc


def load_models(city: str) -> dict[int, dict]:
    return {h: joblib.load(MODELS / f"{city}_h{h}.joblib") for h in HORIZONS
            if (MODELS / f"{city}_h{h}.joblib").exists()}


def forecast(city: str) -> dict:
    history, cams_future, wxfc = fetch_recent(city)
    feats = add_features(history)
    issued = feats.index[-1]
    rows = []
    for h, bundle in load_models(city).items():
        f = add_forecast_features(feats, wxfc, h) if bundle.get("variant") == "weather" else feats
        pred = float(bundle["model"].predict(f.iloc[[-1]][bundle["features"]])[0])
        valid = issued + pd.Timedelta(hours=h)
        cams = cams_future.get(valid)
        rows.append({
            "horizon_h": h, "valid_time": valid, "pm2_5": round(max(pred, 0.0), 1),
            "category": aqi_category(pred),
            "cams_pm2_5": None if cams is None or pd.isna(cams) else round(float(cams), 1),
        })
    return {
        "city": city,
        "issued": issued,
        "current_pm2_5": round(float(history[TARGET].iloc[-1]), 1),
        "last24_mean": round(float(history[TARGET].tail(24).mean()), 1),
        "forecasts": pd.DataFrame(rows),
        "history": history[[TARGET]].tail(7 * 24),
    }
