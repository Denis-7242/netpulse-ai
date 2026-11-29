"""DEV-ONLY synthetic data so the team can build the pipeline before real data exists.
Never report results from this data as real findings."""
import numpy as np
import pandas as pd
from netpulse import config as C


def make_synthetic(days=30, freq="5min", seed=42):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2026-01-01", periods=int(days * 24 * 60 / 5), freq=freq)
    hour = np.asarray(t.hour + t.minute / 60, dtype=float)
    load = 0.5 + 0.35 * np.sin((hour - 9) / 24 * 2 * np.pi) ** 2
    load = load * np.where(np.asarray(t.dayofweek) >= 5, 0.6, 1.0) + rng.normal(0, 0.04, len(t))
    load = np.clip(load, 0.05, 1.0)

    # congestion episodes: load spikes then decays
    for s in rng.choice(len(t) - 40, size=days // 3, replace=False):
        load[s:s + 30] = np.clip(load[s:s + 30] + np.linspace(0.4, 0.1, 30), 0, 1.2)

    latency = 15 + 80 * load**3 + rng.gamma(2, 2, len(t))
    jitter = 1 + 12 * load**2 + rng.gamma(1.5, 1, len(t))
    loss = np.clip((load - 0.8) * 15 + rng.normal(0, 0.2, len(t)), 0, None)
    thr = np.clip(100 * (1.1 - load) + rng.normal(0, 4, len(t)), 1, None)
    util = np.clip(load * 100, 0, 100)

    anomaly = np.zeros(len(t), dtype=int)
    for s in rng.choice(len(t) - 10, size=days * 2, replace=False):
        k = rng.integers(2, 8)
        latency[s:s + k] *= rng.uniform(3, 6)
        loss[s:s + k] += rng.uniform(5, 20)
        anomaly[s:s + k] = 1

    df = pd.DataFrame({C.TIME_COL: t, "latency_ms": latency, "jitter_ms": jitter,
                       "packet_loss_pct": loss, "throughput_mbps": thr,
                       "bandwidth_util_pct": util, C.ANOMALY_LABEL: anomaly})
    df[C.CONDITION_LABEL] = label_condition(df)
    return df


def label_condition(df):
    poor = (df.latency_ms > C.FAIR_MAX_LATENCY) | (df.packet_loss_pct > C.FAIR_MAX_LOSS)
    good = (df.latency_ms <= C.GOOD_MAX_LATENCY) & (df.packet_loss_pct <= C.GOOD_MAX_LOSS)
    return np.where(poor, "Poor", np.where(good, "Good", "Fair"))
