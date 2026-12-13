"""Train and evaluate PM2.5 forecasters against honest baselines.

Split is strictly by time (no shuffling):
    train | valid (3 months, early stopping + model selection) | test (last 12 months)
The 12-month test window always contains a full winter smog season.

Two model variants are trained per horizon:
    base     : features known at issue time (lags, current weather, calendar)
    weather  : base + weather *forecasts* for the target hour (as issued at the time)
The variant with the lower *validation* MAE is shipped; the test set is only used to report.

Usage:
    python -m aqnow.train --city lahore
"""
from __future__ import annotations

import argparse
import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from .config import CITIES, DATA_RAW, HORIZONS, MODELS, REPORTS, TARGET
from .features import make_supervised


def metrics(y_true: pd.Series, y_pred) -> dict[str, float]:
    yp_all = pd.Series(np.asarray(y_pred, dtype=float), index=y_true.index)
    m = y_true.notna() & yp_all.notna()
    yt, yp = y_true[m], yp_all[m]
    # "Unhealthy" per US EPA (2024 breakpoints): PM2.5 > 55.4 ug/m3
    hit = ((yt > 55.4) == (yp > 55.4)).mean()
    return {
        "MAE": round(float(mean_absolute_error(yt, yp)), 2),
        "RMSE": round(float(np.sqrt(mean_squared_error(yt, yp))), 2),
        "unhealthy_class_acc": round(float(hit), 3),
        "n": int(m.sum()),
    }


def split_by_time(X: pd.DataFrame, y: pd.Series, test_months: int = 12, valid_months: int = 3):
    end = X.index.max()
    test_start = end - pd.DateOffset(months=test_months)
    valid_start = test_start - pd.DateOffset(months=valid_months)
    tr = X.index < valid_start
    va = (X.index >= valid_start) & (X.index < test_start)
    te = X.index >= test_start
    return (X[tr], y[tr]), (X[va], y[va]), (X[te], y[te])


def fit_lgbm(Xtr, ytr, Xva, yva) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(
        n_estimators=3000, learning_rate=0.03, num_leaves=63,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        objective="l1", verbose=-1,
    )
    model.fit(Xtr, ytr, eval_X=(Xva,), eval_y=(yva,), callbacks=[lgb.early_stopping(200, verbose=False)])
    return model


def run(city: str) -> dict:
    df = pd.read_parquet(DATA_RAW / f"{city}.parquet").asfreq("h")
    fc_path = DATA_RAW / f"{city}_wxfc.parquet"
    wxfc = pd.read_parquet(fc_path).asfreq("h") if fc_path.exists() else None
    report: dict = {"city": city, "target": TARGET, "horizons": {}}
    MODELS.mkdir(parents=True, exist_ok=True)

    for h in HORIZONS:
        variants = {"base": make_supervised(df, h)}
        if wxfc is not None:
            variants["weather"] = make_supervised(df, h, wxfc=wxfc)

        fitted = {}
        for name, (X, y) in variants.items():
            (Xtr, ytr), (Xva, yva), (Xte, yte) = split_by_time(X, y)
            model = fit_lgbm(Xtr, ytr, Xva, yva)
            fitted[name] = {
                "model": model, "Xtr": Xtr, "ytr": ytr, "Xte": Xte, "yte": yte,
                "valid_MAE": round(float(mean_absolute_error(yva, model.predict(Xva))), 2),
                "test": metrics(yte, model.predict(Xte)),
            }
        chosen = min(fitted, key=lambda k: fitted[k]["valid_MAE"])
        best = fitted[chosen]
        Xte, yte, ytr = best["Xte"], best["yte"], best["ytr"]

        # Baselines: what you'd get with zero ML
        persistence = Xte[TARGET]                       # "it stays as it is now"
        mean24 = Xte[f"{TARGET}_mean24"]                # "same as the last day's average"
        clim = ytr.groupby([ytr.index.month, ytr.index.hour]).mean()
        tgt_time = Xte.index + pd.Timedelta(hours=h)
        climatology = clim.reindex(list(zip(tgt_time.month, tgt_time.hour))).values

        res = {
            "persistence": metrics(yte, persistence),
            "mean_last_24h": metrics(yte, mean24),
            "climatology": metrics(yte, climatology),
            "lightgbm": best["test"],
            "variants": {k: {"valid_MAE": v["valid_MAE"], "test_MAE": v["test"]["MAE"]} for k, v in fitted.items()},
            "chosen_variant": chosen,
            "best_iteration": int(best["model"].best_iteration_ or best["model"].n_estimators),
            "test_period": [str(Xte.index.min()), str(Xte.index.max())],
        }
        res["lightgbm_vs_persistence_MAE_gain"] = round(1 - res["lightgbm"]["MAE"] / res["persistence"]["MAE"], 3)
        res["lightgbm_vs_climatology_MAE_gain"] = round(1 - res["lightgbm"]["MAE"] / res["climatology"]["MAE"], 3)
        imp = pd.Series(best["model"].feature_importances_, index=best["Xtr"].columns).sort_values(ascending=False)
        res["top_features"] = imp.head(10).index.tolist()
        report["horizons"][f"t+{h}h"] = res

        joblib.dump({"model": best["model"], "features": best["Xtr"].columns.tolist(), "variant": chosen},
                    MODELS / f"{city}_h{h}.joblib")
        print(f"[{city} t+{h}h] MAE  persistence={res['persistence']['MAE']}  climatology={res['climatology']['MAE']}  "
              + "  ".join(f"{k}={v['test']['MAE']}" for k, v in fitted.items())
              + f"  -> shipped: {chosen}")

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"metrics_{city}.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--city", choices=list(CITIES), default="lahore")
    run(p.parse_args().city)


if __name__ == "__main__":
    main()
