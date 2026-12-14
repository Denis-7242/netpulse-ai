"""One-call pipeline used by the dashboard: raw data -> clean -> features -> train -> score."""
import numpy as np
import pandas as pd
from netpulse import config as C
from netpulse.data.cleaning import clean, load_ping_log
from netpulse.data.split import time_split
from netpulse.data.synthetic import make_synthetic
from netpulse.features.engineering import add_features
from netpulse.models import anomaly, classification, prediction

MIN_ROWS = 300   # below this the models would be trained on too little data to mean anything


def build_dataset(source, freq="5min", horizon=2, label_mode="absolute", start=None):
    if source == "synthetic":
        raw = make_synthetic()
    else:
        path = C.RAW_DIR / "ping_log.csv"
        if not path.exists():
            raise FileNotFoundError("No data/raw/ping_log.csv yet. Start the collector first.")
        raw = load_ping_log(path)
    if start:
        raw = raw[raw[C.TIME_COL] >= pd.Timestamp(start)]
    df = add_features(clean(raw, freq=freq), horizon=horizon, label_mode=label_mode)
    if len(df) < MIN_ROWS:
        raise ValueError(f"Only {len(df)} usable rows (need at least {MIN_ROWS}). "
                         "Let the collector run longer without gaps.")
    return df


def fit_and_score(df, horizon=2):
    """Train the three models on the OLDEST 70%, then score every row. `period` says which part each row is from,
    so the dashboard can show honest (unseen) results by default."""
    tr, va, te = time_split(df, gap=horizon)
    m_pred, m_clf, m_ano = prediction.train(tr), classification.train(tr), anomaly.train(tr)

    out = df.copy()
    out["pred_latency"] = prediction.predict(m_pred, out)
    proba, classes = classification.predict_proba(m_clf, out)
    out["risk_poor"] = proba[:, classes.index("Poor")] if "Poor" in classes else 0.0
    out["pred_condition"] = classification.predict(m_clf, out)
    out["anomaly"] = anomaly.predict(m_ano, out)
    out["anomaly_score"] = anomaly.score(m_ano, out)

    period = np.array(["gap"] * len(out), dtype=object)
    n = len(out)
    a, b = int(n * 0.70), int(n * 0.85)
    period[:a], period[a + horizon:b], period[b + horizon:] = "train", "val", "test"
    out["period"] = period
    return out, {"prediction": m_pred, "classification": m_clf, "anomaly": m_ano}
