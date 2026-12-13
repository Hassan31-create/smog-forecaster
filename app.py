"""Smog Forecaster: Streamlit dashboard. Run: streamlit run app.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from aqnow.config import CITIES, REPORTS, TARGET  # noqa: E402
from aqnow.predict import forecast  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"  # validated categorical slots 1 and 2
STATUS = {  # reserved status colors, always shown with an icon + label
    "Good": ("#0aac23", "🟢"),
    "Moderate": ("#fbb315", "🟡"),
    "Unhealthy for sensitive groups": ("#f18a59", "🟠"),
    "Unhealthy": ("#dc3c3d", "🔴"),
    "Very unhealthy": ("#dc3c3d", "🟣"),
    "Hazardous": ("#dc3c3d", "🟤"),
}

st.set_page_config(page_title="Smog Forecaster", page_icon="🌫️", layout="wide")


@st.cache_data(ttl=3600, show_spinner="Fetching the latest air-quality and weather data…")
def get_forecast(city: str) -> dict:
    return forecast(city)


@st.cache_data
def get_metrics(city: str) -> dict | None:
    p = REPORTS / f"metrics_{city}.json"
    return json.loads(p.read_text()) if p.exists() else None


st.title("🌫️ Smog Forecaster")
st.caption("PM2.5 forecasts 24–72 hours ahead for South Asian cities, made by a LightGBM model "
           "retrained on 4 years of hourly data. Updated every hour.")

city = st.selectbox("City", list(CITIES), format_func=str.title)

try:
    r = get_forecast(city)
except Exception as exc:  # upstream API down / rate limited
    st.error(f"Couldn't reach the data source right now ({exc}). Please try again in a few minutes.")
    st.stop()

fc = r["forecasts"]

# --- Headline tiles -----------------------------------------------------------
cols = st.columns(1 + len(fc))
cols[0].metric("Now", f"{r['current_pm2_5']:.0f} µg/m³", help=f"Last 24h average: {r['last24_mean']:.0f} µg/m³")
cols[0].caption(f"Issued {r['issued']:%a %d %b, %H:%M} local")
for col, row in zip(cols[1:], fc.itertuples()):
    color, icon = STATUS[row.category]
    col.metric(f"In {row.horizon_h} h", f"{row.pm2_5:.0f} µg/m³")
    col.markdown(f"{icon} **{row.category}**  \n<span style='color:#666'>{row.valid_time:%a %d %b, %H:%M}</span>",
                 unsafe_allow_html=True)

# --- Chart: last 7 days + forecast points --------------------------------------
hist = r["history"].reset_index().rename(columns={"time": "Time", TARGET: "PM2.5"})
hist["Series"] = "Last 7 days"
pts = fc.rename(columns={"valid_time": "Time", "pm2_5": "PM2.5"})[["Time", "PM2.5", "category", "horizon_h"]]
pts["Series"] = "Forecast"

color = alt.Color("Series:N", scale=alt.Scale(domain=["Last 7 days", "Forecast"], range=[BLUE, ORANGE]),
                  legend=alt.Legend(orient="top", title=None))
x = alt.X("Time:T", title=None, axis=alt.Axis(format="%a %d", grid=False, tickCount="day"))
y = alt.Y("PM2.5:Q", title="PM2.5 (µg/m³)", axis=alt.Axis(gridColor="#e7e7e7", domain=False, tickCount=5))

nearest = alt.selection_point(nearest=True, on="pointerover", fields=["Time"], empty=False)
line = alt.Chart(hist).mark_line(strokeWidth=2).encode(x=x, y=y, color=color)
hover_rule = alt.Chart(hist).mark_rule(color="#c2c2c2").encode(
    x="Time:T", opacity=alt.condition(nearest, alt.value(1), alt.value(0)),
    tooltip=[alt.Tooltip("Time:T", format="%a %d %b %H:%M"), alt.Tooltip("PM2.5:Q", format=".0f")],
).add_params(nearest)
dots = alt.Chart(pts).mark_point(filled=True, size=140, stroke="white", strokeWidth=2, opacity=1).encode(
    x=x, y=y, color=color,
    tooltip=[alt.Tooltip("Time:T", format="%a %d %b %H:%M"), alt.Tooltip("PM2.5:Q", format=".0f"),
             alt.Tooltip("category:N", title="Category"), alt.Tooltip("horizon_h:Q", title="Hours ahead")],
)
labels = alt.Chart(pts).mark_text(dy=-16, color="#191919", fontSize=12).encode(
    x="Time:T", y="PM2.5:Q", text=alt.Text("PM2.5:Q", format=".0f"))
threshold = alt.Chart(pd.DataFrame({"y": [55.4]})).mark_rule(color="#666666", strokeDash=[4, 4], strokeWidth=1).encode(y="y:Q")
thr_label = alt.Chart(pd.DataFrame({"y": [55.4], "t": [hist["Time"].min()]})).mark_text(
    align="left", dy=-7, color="#666666", fontSize=11).encode(x="t:T", y="y:Q", text=alt.value("Unhealthy above 55.4"))

st.altair_chart((line + hover_rule + threshold + thr_label + dots + labels).properties(height=360),
                width="stretch")

# --- Details ---------------------------------------------------------------------
with st.expander("Forecast table (with the CAMS physics model for comparison)"):
    st.dataframe(fc.rename(columns={
        "horizon_h": "Hours ahead", "valid_time": "Valid time", "pm2_5": "Our forecast (µg/m³)",
        "category": "EPA category", "cams_pm2_5": "CAMS forecast (µg/m³)"}), hide_index=True)

m = get_metrics(city)
if m:
    with st.expander("How accurate is it? (back-test on the most recent 12 months)"):
        rows = [{"Horizon": h, "Model MAE": v["lightgbm"]["MAE"], "Persistence MAE": v["persistence"]["MAE"],
                 "Climatology MAE": v["climatology"]["MAE"],
                 "Improvement vs persistence": f"{v['lightgbm_vs_persistence_MAE_gain']:+.0%}"}
                for h, v in m["horizons"].items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("MAE = mean absolute error in µg/m³ (lower is better). Persistence = 'it will stay as it is now'. "
                   "Climatology = the historical average for that month and hour.")

with st.expander("About this project"):
    st.markdown("""
- **Why:** winter smog in Lahore and Delhi regularly reaches *hazardous* levels. A 1–3 day warning lets
  schools, hospitals and families plan ahead.
- **Data:** hourly CAMS air-quality estimates + ERA5 weather (via Open-Meteo), Aug 2022 onward.
- **Model:** one LightGBM model per city and horizon, using features available at forecast time only
  (lags, rolling stats, boundary-layer ventilation, wind vectors, crop-burning season).
- **Limitations:** the training target is the CAMS *model estimate*, not ground sensors (validation
  against OpenAQ sensors is in progress). EPA categories are defined on 24-hour averages, so treat them as a guide here.
""")

st.caption("Data: Copernicus Atmosphere Monitoring Service (CAMS) and ERA5 via [Open-Meteo](https://open-meteo.com). "
           "Not an official health advisory.")
