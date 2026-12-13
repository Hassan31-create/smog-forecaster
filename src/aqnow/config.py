"""Project-wide settings: cities, variables, paths, forecast horizons."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

# South Asian cities with severe winter smog. Coordinates = city centre.
CITIES: dict[str, dict[str, float | str]] = {
    "lahore": {"lat": 31.55, "lon": 74.34, "tz": "Asia/Karachi"},
    "delhi": {"lat": 28.61, "lon": 77.21, "tz": "Asia/Kolkata"},
    "karachi": {"lat": 24.86, "lon": 67.01, "tz": "Asia/Karachi"},
    "islamabad": {"lat": 33.68, "lon": 73.05, "tz": "Asia/Karachi"},
}

# Open-Meteo CAMS global air-quality data starts in Aug 2022.
START_DATE = "2022-08-01"

AQ_VARS = ["pm2_5", "pm10", "nitrogen_dioxide", "carbon_monoxide", "aerosol_optical_depth", "dust"]
WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "surface_pressure",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "boundary_layer_height",
]

# Weather *forecasts* as they were issued at the time (Open-Meteo Previous Runs API).
# Archive starts 2024-01-21; boundary-layer height is not archived.
FC_START = "2024-02-01"
FC_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
    "surface_pressure",
    "cloud_cover",
]

TARGET = "pm2_5"
HORIZONS = [24, 48, 72]  # hours ahead
