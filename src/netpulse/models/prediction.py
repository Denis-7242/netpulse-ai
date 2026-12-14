"""TASK A - PREDICTION: what will latency be `horizon` steps from now? (Random Forest regression)
Interface (same for every model module): train(df) -> model, predict(model, df), evaluate(model, df) -> dict"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from netpulse.features.engineering import feature_columns

TARGET = "target_latency_next"


def _y(df, mode):
    y = df[TARGET].to_numpy(float)
    return np.log1p(y) - np.log1p(df["latency_ms"].to_numpy(float)) if mode == "change" else y


def _back(p, df, mode):
    """'change' models predict log(1+future) - log(1+now); turn that back into milliseconds."""
    if mode != "change":
        return p
    return np.clip(np.expm1(np.log1p(df["latency_ms"].to_numpy(float)) + p), 0, None)


def train(df, n_estimators=200, seed=42, mode="level"):
    feats = feature_columns(df)
    rf = RandomForestRegressor(n_estimators=n_estimators, min_samples_leaf=3, n_jobs=-1, random_state=seed)
    rf.fit(df[feats], _y(df, mode))
    return {"model": rf, "features": feats, "mode": mode}


def train_xgb(df, seed=42, mode="level"):
    """XGBoost: gradient-boosted trees. Often stronger than Random Forest on tabular features."""
    from xgboost import XGBRegressor
    feats = feature_columns(df)
    xgb = XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
                       colsample_bytree=0.8, random_state=seed, n_jobs=-1)
    xgb.fit(df[feats], _y(df, mode))
    return {"model": xgb, "features": feats, "mode": mode}


def predict(m, df):
    return _back(m["model"].predict(df[m["features"]]), df, m.get("mode", "level"))


def _scores(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": float(np.sqrt(mean_squared_error(y, p))), "R2": r2_score(y, p)}


def evaluate(m, df):
    return _scores(df[TARGET], predict(m, df))


def evaluate_naive(df):
    """Baseline to beat: 'latency in 10 min = latency now'. A model that can't beat this is useless."""
    return _scores(df[TARGET], df["latency_ms"])


def importances(m, top=10):
    imp = sorted(zip(m["features"], m["model"].feature_importances_), key=lambda x: -x[1])
    return imp[:top]
