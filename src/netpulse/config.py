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
