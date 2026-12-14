import numpy as np
import pytest
from netpulse.data.cleaning import clean
from netpulse.data.split import time_split
from netpulse.data.synthetic import make_synthetic
from netpulse.features.engineering import add_features
from netpulse.models import anomaly, classification, prediction


@pytest.fixture(scope="module")
def parts():
    return time_split(add_features(clean(make_synthetic(days=10)), horizon=2), gap=2)


def test_xgboost_and_svm(parts):
    tr, _, te = parts
    p = prediction.predict(prediction.train_xgb(tr), te)
    assert len(p) == len(te) and np.isfinite(p).all()
    c = classification.predict(classification.train_svm(tr), te)
    assert set(c) <= {"Good", "Fair", "Poor"}


def test_lstm_aligns_and_learns(parts):
    from netpulse.models import lstm
    tr, va, te = parts
    m = lstm.train(tr, va, epochs=3)
    p = lstm.predict(m, te)
    assert len(p) == len(te) and np.isnan(p[:11]).all() and np.isfinite(p[11:]).all()
    assert lstm.evaluate(m, te)["MAE"] < 100


def test_autoencoder_flags_about_contamination(parts):
    from netpulse.models import autoencoder
    tr, _, te = parts
    m = autoencoder.train(tr, epochs=10)
    assert 0 <= autoencoder.evaluate(m, te)["flagged_pct"] < 15


def test_lstm_change_mode_returns_milliseconds(parts):
    from netpulse.models import lstm
    tr, va, te = parts
    m = lstm.train(tr, va, epochs=3, mode="change")
    p = lstm.predict(m, te)
    assert np.isnan(p[:11]).all() and np.isfinite(p[11:]).all() and (p[11:] >= 0).all()
    assert lstm.evaluate(m, te)["MAE"] < 150
