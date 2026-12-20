"""
Loads the deployed model bundle (trained by train_model.py, mirroring
Chennai_AQI_Full_Pipeline-2.ipynb Part 3) and produces a next-day AQI
forecast from a station's live 30-day history.

build_live_feature_row() mirrors the notebook's Part 3 cell 36 exactly,
including its fallback for WD2M / PRECTOTCORR, which aren't present in the
live Open-Meteo feed (only in the historical training CSV): WD2M defaults
to NaN, PRECTOTCORR defaults to 0.0 — same as the notebook, and the trained
RandomForestRegressor handles the NaN natively (scikit-learn's tree
ensembles support missing values).
"""

import os
import numpy as np
import pandas as pd
import joblib

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "aqi_model.pkl")

MIN_DAYS_REQUIRED = 7  # need at least 7 days of live history for AQI_roll7 / AQI_lag7

_bundle = None
_load_attempted = False


def _load_bundle():
    global _bundle, _load_attempted
    if _load_attempted:
        return _bundle
    _load_attempted = True
    if os.path.exists(MODEL_PATH):
        try:
            _bundle = joblib.load(MODEL_PATH)
        except Exception as e:
            print(f"[forecast] Found model file but failed to load it: {e}")
            _bundle = None
    return _bundle


def build_live_feature_row(history_df: pd.DataFrame, station: str, stations: list):
    """Mirrors notebook Part 3 cell 36's build_live_feature_row()."""
    g = history_df[history_df["Station"] == station].sort_values("Date").reset_index(drop=True)
    n = len(g)
    if n < MIN_DAYS_REQUIRED:
        return None, n

    latest = g.iloc[-1]
    row = {
        "AQI_today": latest["AQI Value"],
        "AQI_lag1": g["AQI Value"].iloc[-2],
        "AQI_lag2": g["AQI Value"].iloc[-3] if n >= 3 else g["AQI Value"].iloc[-2],
        "AQI_lag3": g["AQI Value"].iloc[-4] if n >= 4 else g["AQI Value"].iloc[-2],
        "AQI_lag7": g["AQI Value"].iloc[-8] if n >= 8 else g["AQI Value"].mean(),
        "AQI_roll3": g["AQI Value"].tail(3).mean(),
        "AQI_roll7": g["AQI Value"].tail(min(7, n)).mean(),
        "T2M_today": latest["T2M"],
        "RH2M_today": latest["RH2M"],
        "WS2M_today": latest["WS2M"],
        "WD2M_today": latest.get("WD2M", np.nan),
        "PRECTOTCORR_today": latest.get("PRECTOTCORR", 0.0),
        "PS_today": latest["PS"],
    }
    tomorrow = pd.to_datetime(latest["Date"]) + pd.Timedelta(days=1)
    row["target_dayofweek"] = tomorrow.dayofweek
    row["target_month"] = tomorrow.month
    row["target_is_weekend"] = int(tomorrow.dayofweek >= 5)
    for s in stations:
        row[f"st_{s}"] = 1 if s == station else 0

    return row, n


def forecast_next_day(history_df: pd.DataFrame, station: str):
    """Returns (forecast_aqi, method, n_days) where method is 'model',
    'persistence', or 'insufficient_history'."""
    bundle = _load_bundle()
    today_aqi = None
    if len(history_df):
        latest_row = history_df[history_df["Station"] == station].sort_values("Date")
        if len(latest_row):
            today_aqi = latest_row.iloc[-1]["AQI Value"]

    if bundle is not None:
        row, n_days = build_live_feature_row(history_df, station, bundle["stations"])
        if row is not None:
            try:
                X_live = pd.DataFrame([row])[bundle["feature_cols"]]
                pred = bundle["model"].predict(X_live)[0]
                return round(float(pred), 1), "model", n_days
            except Exception as e:
                print(f"[forecast] Model prediction failed, falling back to persistence: {e}")
        else:
            # Not enough live history yet for lag features
            if today_aqi is not None:
                return round(float(today_aqi), 1), "persistence_insufficient_history", n_days
            return None, "insufficient_history", n_days

    # No model loaded at all -> persistence fallback
    if today_aqi is None:
        return None, "unavailable", 0
    return round(float(today_aqi), 1), "persistence", len(history_df)
