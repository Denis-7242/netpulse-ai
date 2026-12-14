"""STEPS 4-5 - FEATURES AND TARGETS.
Windows/lags are counted in STEPS (rows). With freq=5min: 3 steps = 15 min, 12 steps = 1 hour."""
import numpy as np
import pandas as pd
from netpulse import config as C
from netpulse.features.labels import label_condition, thresholds

ROLL_WINDOWS = (3, 6, 12)
LAGS = (1, 2, 3, 6)


def add_features(df, horizon=2, label_mode="absolute"):
    """
    Adds (1) features that use ONLY the past/present, (2) targets that look `horizon` steps ahead.
      target_latency_next   -> regression: latency `horizon` steps from now
      target_condition_next -> classification: Good/Fair/Poor `horizon` steps from now
      target_poor_next      -> 0/1 risk of degradation (Poor) `horizon` steps from now
    """
    df = df.sort_values(C.TIME_COL).reset_index(drop=True).copy()
    base = [c for c in C.FEATURES + ["bandwidth_util_pct"] if c in df]

    # label thresholds: fixed, or relative to this network's normal level (taken from the TRAINING span only)
    normal_ms = df["latency_ms"].iloc[: max(int(len(df) * 0.7), 1)].median()
    th = thresholds(label_mode, normal_ms)
    df[C.CONDITION_LABEL] = label_condition(df, th["good_lat"], th["poor_lat"])
    df["good_latency_thr"], df["poor_latency_thr"] = th["good_lat"], th["poor_lat"]
    df["condition_code"] = df[C.CONDITION_LABEL].map({"Good": 0, "Fair": 1, "Poor": 2})   # known now; lets models start from "same as now"

    # time-of-day patterns (sin/cos so 23:55 and 00:05 are 'close')
    t = df[C.TIME_COL]
    frac = (t.dt.hour + t.dt.minute / 60) / 24
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * frac), np.cos(2 * np.pi * frac)
    df["is_weekend"] = (t.dt.day_of_week >= 5).astype(int)

    # SEGMENTS: if the collector was off (laptop asleep), the data has holes. Rolling windows and lags must
    # never reach across a hole, so every calculation below happens inside one continuous segment.
    step = t.diff().median()
    df["segment"] = (t.diff() > step * 1.5).cumsum()
    g = df.groupby("segment")

    def roll(c, w, fn):
        return getattr(g[c].rolling(w, min_periods=w), fn)().reset_index(level=0, drop=True)

    for c in base:
        for w in ROLL_WINDOWS:
            df[f"{c}_mean{w}"], df[f"{c}_std{w}"] = roll(c, w, "mean"), roll(c, w, "std")
        for lag in LAGS:
            df[f"{c}_lag{lag}"] = g[c].shift(lag)
        df[f"{c}_diff1"] = g[c].diff()
    df["latency_max6"] = roll("latency_ms", 6, "max")

    df["target_latency_next"] = g["latency_ms"].shift(-horizon)
    df["target_condition_next"] = g[C.CONDITION_LABEL].shift(-horizon)
    df["target_poor_next"] = (df["target_condition_next"] == "Poor").astype(float)
    df.loc[df["target_condition_next"].isna(), "target_poor_next"] = np.nan

    return df.dropna(subset=["target_latency_next"] + [f"latency_ms_lag{max(LAGS)}", "latency_ms_mean12"]).reset_index(drop=True)


def feature_columns(df):
    """Every column a model may use as input (never targets, labels or the timestamp)."""
    skip = {C.TIME_COL, C.ANOMALY_LABEL, C.CONDITION_LABEL, "segment", "good_latency_thr", "poor_latency_thr"}
    return [c for c in df.columns if c not in skip and not c.startswith("target_")]
