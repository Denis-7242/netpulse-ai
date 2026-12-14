import numpy as np
import pandas as pd
import pytest
from netpulse.data.cleaning import clean
from netpulse.data.split import time_split
from netpulse.data.synthetic import make_synthetic
from netpulse.explain import describe_feature, explain_row, make_explainer, sentence
from netpulse.features.engineering import add_features
from netpulse.models import prediction
from netpulse.reporting import build_tables, draft_sentences


def test_plain_english_names():
    assert describe_feature("latency_ms_mean3") == "average latency over the last 15 minutes"
    assert describe_feature("jitter_ms_std12") == "variability of jitter over the last 60 minutes"
    assert describe_feature("packet_loss_pct_lag2") == "packet loss 10 minutes ago"
    assert describe_feature("hour_cos") == "time of day"
    assert describe_feature("something_else") == "something_else"


def test_shap_contributions_add_up_to_the_forecast():
    shap = pytest.importorskip("shap")
    tr, _, te = time_split(add_features(clean(make_synthetic(days=8)), horizon=2), gap=2)
    m = prediction.train(tr, n_estimators=40)
    ex = make_explainer(m)
    row = te.iloc[[5]]
    top, base = explain_row(m, ex, row, k=len(m["features"]))
    forecast = prediction.predict(m, row)[0]
    assert abs(base + top.contribution_ms.sum() - forecast) < 0.5
    assert sentence(top.iloc[0]).endswith("ms")


def test_report_tables_and_sentences():
    df = pd.DataFrame([
        {"task": "Latency prediction", "model": "Naive (latency now)", "MAE": 20.0, "RMSE": 40.0, "R2": 0.3},
        {"task": "Latency prediction", "model": "Random Forest", "MAE": 15.0, "RMSE": 35.0, "R2": 0.4},
        {"task": "Latency prediction", "model": "LSTM", "MAE": 16.0, "RMSE": 36.0, "R2": 0.38},
        {"task": "Future condition", "model": "Naive (condition now)", "accuracy": .8, "macro_F1": .7, "Poor_precision": .6, "Poor_recall": .6},
        {"task": "Future condition", "model": "Random Forest", "accuracy": .85, "macro_F1": .75, "Poor_precision": .7, "Poor_recall": .65},
        {"task": "Anomaly detection", "model": "Isolation Forest", "flagged_pct": 3.1},
        {"task": "Anomaly detection", "model": "Autoencoder", "flagged_pct": 3.4, "agreement_with_IF": 0.3}])
    t = build_tables(df)
    assert "| Random Forest | 15.00 | 35.00 | 0.40 |" in t and "not applicable" in t
    s = draft_sentences(df)
    assert "25% lower" in s[0] and "macro-F1 0.75" in s[1] and "30% overlap" in s[2]


def test_dry_run_results_are_refused(tmp_path, monkeypatch):
    import subprocess, sys
    from netpulse import config as C
    (tmp_path / "reports").mkdir()
    pd.DataFrame([{"task": "Latency prediction", "model": "Naive (latency now)", "MAE": 1.0, "RMSE": 1.0, "R2": 0.0,
                   "dry_run": True, "train_rows": 120}]).to_csv(tmp_path / "reports" / "model_comparison_ping.csv", index=False)
    monkeypatch.setattr(C, "ROOT", tmp_path)
    import runpy
    monkeypatch.setattr(sys, "argv", ["make_report_tables.py", "--source", "ping"])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(__import__("pathlib").Path(__file__).resolve().parents[1] / "scripts" / "make_report_tables.py"), run_name="__main__")
    assert "DRY RUN" in str(e.value)
