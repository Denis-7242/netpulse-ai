import numpy as np
from netpulse.crossval import make_folds, run_cv, summarise
from netpulse.data.cleaning import clean
from netpulse.data.synthetic import make_synthetic
from netpulse.features.engineering import add_features
from netpulse.reporting import build_cv_tables


def test_folds_only_train_on_the_past_and_do_not_overlap():
    f = make_folds(400, folds=4)
    assert len(f) == 4 and f[0][1] == 160
    for (a, t0, t1), nxt in zip(f, f[1:] + [None]):
        assert a < t0 < t1                      # training ends before the test block starts (with a gap)
        if nxt: assert t1 == nxt[1]             # blocks are consecutive, no overlap
    assert f[-1][2] == 400


def test_run_cv_end_to_end_and_tables():
    df = add_features(clean(make_synthetic(days=9)), horizon=2)
    folds = run_cv(df, folds=3, fast=True)
    assert folds.fold.nunique() == 3
    info = folds.drop_duplicates("fold").sort_values("fold")
    assert info.test_from.is_monotonic_increasing and info.train_rows.is_monotonic_increasing   # window moves forward, training grows
    assert (info.test_from > info.test_to.shift(1).fillna(info.test_from.min() - np.timedelta64(1, "D"))).all()   # test blocks never overlap
    s = summarise(folds)
    assert {"Random Forest", "XGBoost"} <= set(s.model)
    t = build_cv_tables(s)
    assert "Folds better than naive" in t and "±" in t
