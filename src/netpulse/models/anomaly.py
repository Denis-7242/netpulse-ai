"""TASK B - ANOMALY DETECTION: is this moment unusual? (Isolation Forest, unsupervised)
Trained on the training period only; no labels needed. If the data HAS an is_anomaly column (synthetic), we can score it."""
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from netpulse import config as C

CANDIDATES = ["latency_ms", "jitter_ms", "packet_loss_pct", "throughput_mbps",
              "latency_ms_std3", "latency_ms_diff1", "packet_loss_pct_diff1"]


def train(df, contamination=0.02, seed=42):
    feats = [c for c in CANDIDATES if c in df]
    iso = IsolationForest(n_estimators=300, contamination=contamination, random_state=seed, n_jobs=-1)
    iso.fit(df[feats])
    return {"model": iso, "features": feats}


def score(m, df):
    """Higher = more anomalous."""
    return -m["model"].score_samples(df[m["features"]])


def predict(m, df):
    return (m["model"].predict(df[m["features"]]) == -1).astype(int)


def evaluate_from(df, pred, sc):
    """Shared scoring so every anomaly detector is judged the same way."""
    out = {"flagged_pct": 100 * float(np.mean(pred))}
    if C.ANOMALY_LABEL in df and df[C.ANOMALY_LABEL].nunique() > 1:
        y = df[C.ANOMALY_LABEL].fillna(0).astype(int)
        out.update(precision=precision_score(y, pred, zero_division=0), recall=recall_score(y, pred, zero_division=0),
                   F1=f1_score(y, pred, zero_division=0), ROC_AUC=roc_auc_score(y, sc))
    return out


def evaluate(m, df):
    return evaluate_from(df, predict(m, df), score(m, df))
