"""Download hourly air-quality and weather data for each city.

Sources (no API key needed):
  * Open-Meteo Air Quality API  -> CAMS global model PM2.5, PM10, NO2, ...
  * Open-Meteo Historical Weather API -> ERA5-based hourly weather

Optional (needs a free key in .env as OPENAQ_API_KEY):
  * OpenAQ v3 -> ground-sensor PM2.5, the "real" truth to beat CAMS against.

Usage:
    python -m aqnow.ingest                 # all cities
    python -m aqnow.ingest --city lahore   # one city
"""
from __future__ import annotations

import argparse
import os
import time
from datetime import date, timedelta

import pandas as pd
import requests

from .config import AQ_VARS, CITIES, DATA_RAW, FC_START, FC_VARS, START_DATE, WEATHER_VARS

AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WX_URL = "https://archive-api.open-meteo.com/v1/archive"
PREV_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
OPENAQ_URL = "https://api.openaq.org/v3"


def _get(url: str, params: dict, headers: dict | None = None, retries: int = 4) -> dict:
    for attempt in range(retries):
        resp = requests.get(url, params=params, headers=headers, timeout=60)
        if resp.status_code == 429 or resp.status_code >= 500:
            time.sleep(2 ** attempt * 5)
            continue
        resp.raise_for_status()
        return resp.json()
    resp.raise_for_status()
    return resp.json()


def _year_chunks(start: str, end: str):
    s, e = date.fromisoformat(start), date.fromisoformat(end)
    while s <= e:
        chunk_end = min(date(s.year, 12, 31), e)
        yield s.isoformat(), chunk_end.isoformat()
        s = chunk_end + timedelta(days=1)


def fetch_open_meteo(url: str, variables: list[str], city: str, start: str, end: str) -> pd.DataFrame:
    c = CITIES[city]
    frames = []
    for s, e in _year_chunks(start, end):
        js = _get(url, {
            "latitude": c["lat"], "longitude": c["lon"],
            "hourly": ",".join(variables),
            "start_date": s, "end_date": e, "timezone": c["tz"],
        })
        frames.append(pd.DataFrame(js["hourly"]))
    df = pd.concat(frames, ignore_index=True)
    df["time"] = pd.to_datetime(df["time"])
    return df.drop_duplicates("time").set_index("time").sort_index()


def fetch_openaq_pm25(city: str, start: str, end: str, radius_m: int = 25_000) -> pd.DataFrame | None:
    """Hourly PM2.5 from the OpenAQ ground sensor nearest the city centre."""
    key = os.getenv("OPENAQ_API_KEY")
    if not key:
        return None
    headers = {"X-API-Key": key}
    c = CITIES[city]
    locs = _get(f"{OPENAQ_URL}/locations", {
        "coordinates": f"{c['lat']},{c['lon']}", "radius": radius_m,
        "parameters_id": 2, "limit": 100,  # 2 = pm25
    }, headers)["results"]
    sensors = [s for loc in locs for s in loc.get("sensors", []) if s["parameter"]["name"] == "pm25"]
    if not sensors:
        print(f"  [openaq] no PM2.5 sensors within {radius_m/1000:.0f} km of {city}")
        return None

    best = None
    for sensor in sensors[:5]:  # try a few, keep the one with the most data
        rows, page = [], 1
        while True:
            js = _get(f"{OPENAQ_URL}/sensors/{sensor['id']}/hours", {
                "datetime_from": start, "datetime_to": end, "limit": 1000, "page": page,
            }, headers)
            res = js.get("results", [])
            rows += [{"time": r["period"]["datetimeTo"]["local"], "pm2_5_obs": r["value"]} for r in res]
            if len(res) < 1000:
                break
            page += 1
            time.sleep(1)  # be polite: free tier is rate limited
        if rows and (best is None or len(rows) > len(best)):
            best = rows
    if not best:
        return None
    df = pd.DataFrame(best)
    df["time"] = pd.to_datetime(df["time"], utc=True).dt.tz_convert(c["tz"]).dt.tz_localize(None)
    return df.drop_duplicates("time").set_index("time").sort_index()


def fetch_weather_forecasts(city: str, start: str, end: str, days: tuple[int, ...] = (1, 2, 3)) -> pd.DataFrame:
    """Archived forecasts: column f'{var}_d{N}' = forecast for that hour made ~N days earlier."""
    variables = [f"{v}_previous_day{n}" for n in days for v in FC_VARS]
    df = fetch_open_meteo(PREV_RUNS_URL, variables, city, start, end)
    return df.rename(columns=lambda c: c.replace("_previous_day", "_d"))


def ingest_city(city: str, end: str | None = None) -> pd.DataFrame:
    # Weather archive lags real time by a few days.
    end = end or (date.today() - timedelta(days=7)).isoformat()
    print(f"[{city}] {START_DATE} -> {end}")
    aq = fetch_open_meteo(AQ_URL, AQ_VARS, city, START_DATE, end)
    wx = fetch_open_meteo(WX_URL, WEATHER_VARS, city, START_DATE, end)
    df = aq.join(wx, how="inner")
    obs = fetch_openaq_pm25(city, START_DATE, end)
    if obs is not None:
        df = df.join(obs, how="left")
        print(f"  [openaq] ground obs coverage: {df['pm2_5_obs'].notna().mean():.0%}")
    df.insert(0, "city", city)
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    out = DATA_RAW / f"{city}.parquet"
    df.to_parquet(out)
    print(f"  saved {len(df):,} rows -> {out.relative_to(DATA_RAW.parents[1])}")
    fc = fetch_weather_forecasts(city, FC_START, end)
    fc.to_parquet(DATA_RAW / f"{city}_wxfc.parquet")
    print(f"  saved {len(fc):,} rows of archived weather forecasts")
    return df


def main() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    p = argparse.ArgumentParser()
    p.add_argument("--city", choices=list(CITIES), help="default: all cities")
    p.add_argument("--end", help="end date YYYY-MM-DD (default: 7 days ago)")
    a = p.parse_args()
    for city in [a.city] if a.city else CITIES:
        ingest_city(city, a.end)


if __name__ == "__main__":
    main()
