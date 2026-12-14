"""Shared constants. Everyone imports from here so column names never drift."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

# Canonical column names for the project dataset
TIME_COL = "timestamp"
FEATURES = ["latency_ms", "jitter_ms", "packet_loss_pct", "throughput_mbps"]
ANOMALY_LABEL = "is_anomaly"      # 0/1, may be missing on real data
CONDITION_LABEL = "condition"     # Good / Fair / Poor

# Starting thresholds for the "condition" label. Justify or tune these in the report.
GOOD_MAX_LATENCY, GOOD_MAX_LOSS = 50, 1.0
FAIR_MAX_LATENCY, FAIR_MAX_LOSS = 120, 3.0

# RELATIVE labels: judge the network against ITS OWN normal level (median latency of the training period).
# Good = up to GOOD_REL x normal;  Poor = beyond POOR_REL x normal. Floors stop a very fast network being
# called 'Poor' for a harmless wobble. Loss thresholds stay absolute (loss is bad on any network).
GOOD_REL, POOR_REL = 1.5, 2.5
REL_MIN_GOOD_MS, REL_MIN_POOR_MS = 30, 60
