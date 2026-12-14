import numpy as np
import pandas as pd
from netpulse.data.synthetic import make_synthetic
from netpulse.data.cleaning import clean
from netpulse.data.split import time_split
from netpulse.features.engineering import add_features, feature_columns


def _df():
    return add_features(clean(make_synthetic(days=7)), horizon=2)


def test_features_use_only_past():
    df = _df()
    # lag1 of row i must equal latency of row i-1
    assert np.allclose(df["latency_ms_lag1"].iloc[1:], df["latency_ms"].iloc[:-1], equal_nan=True)


def test_target_is_future():
    df = _df()
    assert np.allclose(df["target_latency_next"].iloc[:-2], df["latency_ms"].iloc[2:], equal_nan=True)


def test_no_target_in_features():
    assert not any(c.startswith("target_") for c in feature_columns(_df()))


def test_split_is_chronological_and_disjoint():
    tr, va, te = time_split(_df(), gap=2)
    assert tr.timestamp.max() < va.timestamp.min() < va.timestamp.max() < te.timestamp.min()


def test_cleaning_handles_failed_pings():
    raw = pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=6, freq="1min").repeat(1),
                        "host": "x", "latency_ms": [10, np.nan, 12, 11, 10, 9],
                        "jitter_ms": 1.0, "packet_loss_pct": [0, 100, 0, 0, 0, 0]})
    out = clean(raw, freq="1min")
    assert out.latency_ms.notna().all() and out.packet_loss_pct.max() == 100


def test_lags_do_not_cross_gaps():
    raw = make_synthetic(days=3)
    gappy = pd.concat([raw.iloc[:300], raw.iloc[400:]])          # collector was off for 100 steps
    df = add_features(clean(gappy), horizon=2)
    assert df["segment"].nunique() == 2
    for _, seg in df.groupby("segment"):
        # inside a segment, lag1 is always the previous row; first rows never borrow from before the hole
        assert np.allclose(seg["latency_ms_lag1"].iloc[1:], seg["latency_ms"].iloc[:-1])
    assert df.groupby("segment").timestamp.min().iloc[1] >= gappy.timestamp.iloc[300] + pd.Timedelta("55min")


def test_relative_labels_adapt_to_slow_network():
    raw = make_synthetic(days=7)
    raw["latency_ms"] = raw.latency_ms * 8                       # a network that is always slow
    absolute = add_features(clean(raw), 2, "absolute")
    relative = add_features(clean(raw), 2, "relative")
    assert (absolute.condition == "Poor").mean() > 0.6           # fixed thresholds call everything Poor
    assert (relative.condition == "Poor").mean() < 0.3           # relative labels still have something to predict
    assert relative.poor_latency_thr.iloc[0] > absolute.poor_latency_thr.iloc[0]


def test_threshold_columns_never_become_features():
    from netpulse.features.engineering import feature_columns
    cols = feature_columns(_df())
    assert "poor_latency_thr" not in cols and "good_latency_thr" not in cols


def test_change_mode_survives_a_level_shift():
    from netpulse.data.split import time_split
    from netpulse.models import prediction
    raw = make_synthetic(days=14)
    raw.loc[int(len(raw) * 0.75):, "latency_ms"] *= 4            # network becomes 4x slower late in the data
    tr, _, te = time_split(add_features(clean(raw), 2), gap=2)
    level = prediction.evaluate(prediction.train(tr, n_estimators=60), te)["MAE"]
    change = prediction.evaluate(prediction.train(tr, n_estimators=60, mode="change"), te)["MAE"]
    naive = prediction.evaluate_naive(te)["MAE"]
    assert change < level and change < 1.5 * naive              # trees on the CHANGE stay near "same as now"


def test_condition_code_is_a_feature_but_labels_are_not():
    from netpulse.features.engineering import feature_columns
    cols = feature_columns(_df())
    assert "condition_code" in cols and "condition" not in cols and "target_condition_next" not in cols
