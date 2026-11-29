# Data decision

## Problem
The proposal names MAWI and CAIDA. These are mostly raw packet traces / topology data.
They do not contain ready-made latency, packet-loss or "degraded" labels. We cannot
train supervised prediction models on them without heavy derivation work.

## Options
| # | Option | Pros | Cons |
|---|---|---|---|
| A | Collect own data with `scripts/collect_metrics.py` (campus / home network) | Real, exactly the metrics we need, original contribution, easy to defend | Needs days of logging; no ground-truth anomaly labels |
| B | Derive metrics from MAWI traces (per-window packets, bytes, flows, retransmissions) | Matches the proposal wording | Heavy parsing, big files, still no latency/loss labels |
| C | Public labelled dataset (e.g. M-Lab NDT speed tests, CICIDS2017 / UNSW-NB15 for anomalies) | Labels and size available | Different schema; must justify fit |
| D | Synthetic data (`make_synthetic.py`) | Instant, labelled | NOT real: dev/testing only, never headline results |

## Recommended (to confirm as a group)
**A + C:** collect our own time series for forecasting and degradation classification;
use a public labelled dataset to validate anomaly detection. Use D only while real data is arriving.
Mention MAWI/CAIDA in the literature review and explain why they were assessed and not used as the main source.

## START TODAY
Someone leaves `collect_metrics.py` running. A week of 1-minute data is ~10,000 rows per host. More days = better forecasting.
Run it on a machine that stays on, e.g. a lab PC or a laptop on charge.

## Decision log (fill in)
- Decision date:
- Chosen option(s):
- Agreed by: Nancy / Lewis / Denis / Edna
- Reason:

## Team decisions to record
- Deep learning framework (PyTorch or TensorFlow): ______
- Python version: ______
- Time-split rule (e.g. first 70% train / 15% val / 15% test by time): ______
- Condition label thresholds (see `config.py`): ______
