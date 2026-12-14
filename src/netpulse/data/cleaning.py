"""STEP 3 - CLEANING. Turns messy raw measurements into a regular, gap-aware time series."""
import numpy as np
import pandas as pd
from netpulse import config as C


def load_ping_log(path):
    """Raw collector file (one row per host per round) -> one row per time bucket is done in clean()."""
    df = pd.read_csv(path)
    df[C.TIME_COL] = pd.to_datetime(df[C.TIME_COL], errors="coerce")
    return df.dropna(subset=[C.TIME_COL])


def clean(df, freq="5min", max_interp_steps=3):
    """
    1. Remove duplicates, impossible values.
    2. A round with 100% loss has no latency (NaN), keep the loss figure: it IS information.
    3. Resample onto a regular grid (average across hosts inside each bucket).
    4. Fill only SHORT gaps (<= max_interp_steps buckets). Long gaps (collector off) stay missing and
       their rows are dropped, we never invent hours of data.
    """
    df = df.drop_duplicates().copy()
    df[C.TIME_COL] = pd.to_datetime(df[C.TIME_COL])

    if "packet_loss_pct" in df:
        df["packet_loss_pct"] = df["packet_loss_pct"].clip(lower=0)   # old logs may contain negative loss (duplicate replies)

    for col, lo, hi in [("latency_ms", 0, 10_000), ("jitter_ms", 0, 10_000),
                        ("packet_loss_pct", 0, 100), ("throughput_mbps", 0, 100_000)]:
        if col in df:
            df.loc[(df[col] < lo) | (df[col] > hi), col] = np.nan

    if "packet_loss_pct" in df and "latency_ms" in df:
        df.loc[df.packet_loss_pct >= 100, "latency_ms"] = np.nan

    num = [c for c in C.FEATURES + ["bandwidth_util_pct", C.ANOMALY_LABEL] if c in df]
    agg = {c: ("max" if c == C.ANOMALY_LABEL else "mean") for c in num}
    out = (df.set_index(C.TIME_COL).sort_index()[num].resample(freq).agg(agg))

    n_missing_buckets = int(out["packet_loss_pct"].isna().sum()) if "packet_loss_pct" in out else 0
    fill = [c for c in out.columns if c != C.ANOMALY_LABEL]
    out[fill] = out[fill].interpolate(limit=max_interp_steps, limit_area="inside")
    out = out.dropna(subset=["latency_ms", "packet_loss_pct"]).reset_index()
    out.attrs["gap_buckets_before_fill"] = n_missing_buckets
    return out
