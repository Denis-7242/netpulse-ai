"""Defines what 'Good / Fair / Poor' means. One definition, used everywhere."""
import numpy as np
from netpulse import config as C


def thresholds(mode="absolute", baseline=None):
    """Latency thresholds (ms). 'absolute' = fixed numbers. 'relative' = multiples of this network's normal latency."""
    if mode == "relative":
        b = float(baseline)
        return {"good_lat": max(C.GOOD_REL * b, C.REL_MIN_GOOD_MS), "poor_lat": max(C.POOR_REL * b, C.REL_MIN_POOR_MS)}
    return {"good_lat": C.GOOD_MAX_LATENCY, "poor_lat": C.FAIR_MAX_LATENCY}


def label_condition(df, good_lat=None, poor_lat=None):
    good_lat = C.GOOD_MAX_LATENCY if good_lat is None else good_lat
    poor_lat = C.FAIR_MAX_LATENCY if poor_lat is None else poor_lat
    poor = (df.latency_ms > poor_lat) | (df.packet_loss_pct > C.FAIR_MAX_LOSS)
    good = (df.latency_ms <= good_lat) & (df.packet_loss_pct <= C.GOOD_MAX_LOSS)
    return np.where(poor, "Poor", np.where(good, "Good", "Fair"))
