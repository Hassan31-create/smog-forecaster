# Smog Forecaster: 24–72h PM2.5 forecasts for South Asian cities

Every winter, Lahore and Delhi rank among the most polluted cities on Earth. Lahore's
mean PM2.5 here is **140 µg/m³ in January versus 36 in April**, about 9× the WHO's
24-hour guideline. Schools close and hospitals fill up, often with little warning.

This project forecasts hourly PM2.5 **24, 48 and 72 hours ahead** so that people,
schools and city officials can act *before* a smog episode instead of during it.

**🔴 Live demo:** _add your Streamlit link here after deploying_

The dashboard (`app.py`) pulls fresh data every hour, shows the last 7 days, and gives
24/48/72h forecasts with EPA health categories for Lahore, Delhi, Karachi and Islamabad.

## Results so far (Lahore, test year = most recent 12 months, never seen in training)

| Horizon | Persistence | Climatology | v1: no weather forecasts | **v2: + weather forecasts** |
|---|---|---|---|---|
| t+24h | 23.37 | 26.22 | 21.41 | **18.81** |
| t+48h | 28.43 | 26.30 | 24.89 | **21.06** |
| t+72h | 30.96 | 26.44 | 27.09 ❌ | **22.32** |

*MAE in µg/m³, lower is better. Full metrics for all four cities are in `reports/`.*

**What changed in v2:** v1 lost to simple seasonal climatology at 72h, because information
available *now* says little about three days out. v2 adds the **weather forecast for the
target day, exactly as it was issued at the time** (Open-Meteo's archive of past forecast
runs), not the weather that actually happened, which would leak the future. Lahore's 72h
error dropped **18%**, and the model now beats every baseline at every horizon in all four cities.
Whether to use the weather variant is decided per city and horizon on the validation
period only.

## Approach

```
Open-Meteo (CAMS PM2.5, ERA5 weather) ─┐
OpenAQ ground sensors (optional) ──────┼─> ingest.py -> features.py -> train.py -> models/ + reports/
                                       ┘
```

- **No leakage by design:** every feature for a forecast made at time *t* uses only data
  available at *t*. Unit tests in `tests/` check this.
- **Time-based split:** train | 3-month validation (early stopping) | last 12 months as test.
- **Domain features:** boundary-layer "ventilation" (stagnant air traps smog), wind vectors,
  crop-burning season flag, cyclical calendar features, lags and rolling stats.
- **Baselines first:** persistence, last-24h mean and month×hour climatology. A model only
  matters if it beats these.

## Quickstart

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -r requirements.txt -e .
pytest -q
python -m aqnow.ingest --city lahore                 # ~1 min, no key needed
python -m aqnow.train  --city lahore
streamlit run app.py                                 # dashboard at localhost:8501
```

Optional: copy `.env.example` to `.env` and add a free [OpenAQ](https://explore.openaq.org/register)
key to pull ground-sensor PM2.5 alongside the model estimates.

## Roadmap

- [x] **Week 1:** data pipeline, features, baselines, LightGBM, leakage tests
- [x] **Deployed** on Streamlit Community Cloud with health advice per forecast
- [ ] **Week 2:** better model
  - [x] Add archived weather *forecasts* as features (fixed the 72h result)
  - [ ] NASA FIRMS fire counts upwind of the city (crop burning)
  - [ ] Ground-truth target from OpenAQ; compare against the CAMS model itself
  - [ ] Multi-city model (Lahore, Delhi, Karachi, Islamabad) + quantile/interval forecasts
- [ ] **Week 3:** ship it
  - [ ] FastAPI `/forecast?city=lahore` endpoint + Docker
  - [ ] Daily GitHub Actions job: ingest -> predict -> publish
  - [ ] Public dashboard (Streamlit) with "unhealthy day" alerts
- [ ] **Week 4:** monitor and tell the story
  - [ ] Drift monitoring and a live accuracy tracker
  - [ ] Write-up: "Can we predict Lahore's smog 3 days out?"

## Data & attribution

Air-quality data: Copernicus Atmosphere Monitoring Service (CAMS) via
[Open-Meteo](https://open-meteo.com/en/docs/air-quality-api). Weather: ERA5 via
[Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api).
Ground sensors: [OpenAQ](https://openaq.org).
Note: CAMS values are model estimates. Ground-sensor validation is part of the roadmap.
