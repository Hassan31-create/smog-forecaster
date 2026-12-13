"""Train and evaluate PM2.5 forecasters against honest baselines.

Split is strictly by time (no shuffling):
    train | valid (3 months, early stopping) | test (last 12 months)
The 12-month test window always contains a full winter smog season.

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


def metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    m = y_true.notna() & pd.Series(y_pred, index=y_true.index).notna()
    yt, yp = y_true[m], pd.Series(y_pred, index=y_true.index)[m]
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


def run(city: str) -> dict:
    df = pd.read_parquet(DATA_RAW / f"{city}.parquet").asfreq("h")
    report: dict = {"city": city, "target": TARGET, "horizons": {}}
    MODELS.mkdir(parents=True, exist_ok=True)

    for h in HORIZONS:
        X, y = make_supervised(df, h)
        (Xtr, ytr), (Xva, yva), (Xte, yte) = split_by_time(X, y)

        # Baselines: what you'd get with zero ML
        persistence = Xte[TARGET]                       # "tomorrow = now"
        mean24 = Xte[f"{TARGET}_mean24"]                # "tomorrow = last day's average"
        clim = ytr.groupby([ytr.index.month, ytr.index.hour]).mean()
        tgt_time = Xte.index + pd.Timedelta(hours=h)
        climatology = pd.Series(clim.reindex(list(zip(tgt_time.month, tgt_time.hour))).values, index=Xte.index)

        model = lgb.LGBMRegressor(
            n_estimators=3000, learning_rate=0.03, num_leaves=63,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            objective="l1", verbose=-1,
        )
        model.fit(Xtr, ytr, eval_X=(Xva,), eval_y=(yva,), callbacks=[lgb.early_stopping(200, verbose=False)])
        pred = model.predict(Xte)

        res = {
            "persistence": metrics(yte, persistence),
            "mean_last_24h": metrics(yte, mean24),
            "climatology": metrics(yte, climatology),
            "lightgbm": metrics(yte, pred),
            "best_iteration": int(model.best_iteration_ or model.n_estimators),
            "test_period": [str(Xte.index.min()), str(Xte.index.max())],
        }
        gain = 1 - res["lightgbm"]["MAE"] / res["persistence"]["MAE"]
        res["lightgbm_vs_persistence_MAE_gain"] = round(gain, 3)
        report["horizons"][f"t+{h}h"] = res

        imp = pd.Series(model.feature_importances_, index=Xtr.columns).sort_values(ascending=False)
        res["top_features"] = imp.head(10).index.tolist()
        joblib.dump({"model": model, "features": Xtr.columns.tolist()}, MODELS / f"{city}_h{h}.joblib")
        print(f"[{city} t+{h}h] MAE  persistence={res['persistence']['MAE']}  "
              f"climatology={res['climatology']['MAE']}  lightgbm={res['lightgbm']['MAE']}  "
              f"({gain:+.0%} vs persistence)")

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"metrics_{city}.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--city", choices=list(CITIES), default="lahore")
    run(p.parse_args().city)


if __name__ == "__main__":
    main()
