import numpy as np
import pandas as pd
from netpulse import config as C
from netpulse.alerts.rules import generate_alerts


def _frame(n=40):
    t = pd.date_range("2026-01-01", periods=n, freq="5min")
    return pd.DataFrame({C.TIME_COL: t, "latency_ms": 20.0, "jitter_ms": 2.0, "packet_loss_pct": 0.0,
                         "pred_latency": 20.0, "risk_poor": 0.0, "anomaly": 0, "anomaly_score": 0.4})


def test_quiet_network_has_no_alerts():
    assert generate_alerts(_frame()).empty


def test_consecutive_flags_merge_into_one_episode():
    df = _frame()
    df.loc[10:15, "pred_latency"] = 300.0           # 6 consecutive steps
    a = generate_alerts(df)
    assert len(a) == 1 and a.iloc[0].points == 6 and a.iloc[0].severity == "Critical"


def test_separate_episodes_stay_separate():
    df = _frame()
    df.loc[3:4, "risk_poor"], df.loc[30:31, "risk_poor"] = 0.9, 0.6
    assert len(generate_alerts(df)) == 2


def test_anomaly_cause_is_named():
    df = _frame()
    df.loc[20, ["anomaly", "packet_loss_pct"]] = [1, 25.0]
    a = generate_alerts(df)
    assert "Anomaly: packet loss" in a.type.values and a.recommendation.str.len().min() > 20
