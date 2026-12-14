"""OBJECTIVE 5 - decision support: turn model outputs into alerts + plain-language recommendations.
Rule-based on purpose: administrators can read, trust and tune every rule."""
import numpy as np
import pandas as pd
from netpulse import config as C

SEVERITIES = ["Info", "Warning", "Critical"]
RISK_WARN, RISK_CRIT = 0.50, 0.80

RECOMMENDATIONS = {
    "Forecast congestion": "Latency is forecast to rise. Check for large downloads/updates or backups, "
                           "review bandwidth use per device, and consider throttling or scheduling heavy traffic.",
    "Degradation risk": "A drop to Poor quality is likely soon. Warn users, check the uplink and Wi-Fi/AP load, "
                        "and prepare to shed non-essential traffic.",
    "Anomaly: packet loss": "Unusual packet loss. Check cables, Wi-Fi signal/interference, and the router or ISP link.",
    "Anomaly: latency spike": "Sudden latency spike. Look for a traffic burst, a misbehaving device, or an ISP routing change.",
    "Anomaly: jitter": "Unstable delay (jitter). Real-time apps (calls, video) will suffer: check Wi-Fi quality and QoS settings.",
    "High packet loss": "Packet loss is above the acceptable limit. Inspect the physical link and wireless coverage.",
}


def _anomaly_kind(df):
    med = df[["latency_ms", "jitter_ms"]].median().clip(lower=1e-6)
    lat, jit = df.latency_ms / med.latency_ms, df.jitter_ms / med.jitter_ms
    return np.where(df.packet_loss_pct > C.FAIR_MAX_LOSS, "Anomaly: packet loss",
                    np.where(lat >= jit, "Anomaly: latency spike", "Anomaly: jitter"))


def _row_alerts(df):
    """One flagged row per (moment, rule)."""
    parts = []
    lat_thr = float(df["poor_latency_thr"].iloc[0]) if "poor_latency_thr" in df else C.FAIR_MAX_LATENCY

    def add(mask, kind, sev, value, text):
        if mask.any():
            parts.append(pd.DataFrame({C.TIME_COL: df.loc[mask, C.TIME_COL], "type": kind if isinstance(kind, str) else kind[mask],
                                       "sev": sev[mask] if hasattr(sev, "__len__") else sev,
                                       "value": value[mask], "detail": text[mask]}))

    m = df.pred_latency > lat_thr
    sev = np.where(df.pred_latency > 2 * lat_thr, 2, 1)
    add(m, "Forecast congestion", sev, df.pred_latency, "Forecast latency " + df.pred_latency.round(0).astype(str) + " ms")

    m = df.risk_poor >= RISK_WARN
    add(m, "Degradation risk", np.where(df.risk_poor >= RISK_CRIT, 2, 1), df.risk_poor,
        "Chance of Poor quality: " + (df.risk_poor * 100).round(0).astype(int).astype(str) + "%")

    m = df.anomaly == 1
    crit = (df.packet_loss_pct > C.FAIR_MAX_LOSS) | (df.latency_ms > lat_thr)
    add(m, _anomaly_kind(df), np.where(crit, 2, 1), df.anomaly_score,
        "Latency " + df.latency_ms.round(0).astype(str) + " ms, loss " + df.packet_loss_pct.round(1).astype(str) + "%")

    m = df.packet_loss_pct > C.FAIR_MAX_LOSS
    add(m, "High packet loss", np.where(df.packet_loss_pct > 3 * C.FAIR_MAX_LOSS, 2, 1), df.packet_loss_pct,
        "Packet loss " + df.packet_loss_pct.round(1).astype(str) + "%")
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[C.TIME_COL, "type", "sev", "value", "detail"])


def generate_alerts(df, step_minutes=5, quiet_steps=3):
    """Consecutive flags of the same type become ONE alert episode (otherwise a 1-hour congestion = 12 alerts)."""
    rows = _row_alerts(df)
    cols = ["start", "end", "severity", "type", "points", "detail", "recommendation"]
    if rows.empty:
        return pd.DataFrame(columns=cols)
    out = []
    for kind, g in rows.sort_values(C.TIME_COL).groupby("type"):
        g = g.reset_index(drop=True)
        ep = (g[C.TIME_COL].diff() > pd.Timedelta(minutes=step_minutes * quiet_steps)).cumsum()
        for _, e in g.groupby(ep):
            peak = e.loc[e["sev"].idxmax() if e["sev"].nunique() > 1 else e["value"].idxmax()]
            out.append({"start": e[C.TIME_COL].min(), "end": e[C.TIME_COL].max(), "severity": SEVERITIES[int(e.sev.max())],
                        "type": kind, "points": len(e), "detail": peak["detail"],
                        "recommendation": RECOMMENDATIONS[kind]})
    res = pd.DataFrame(out, columns=cols)
    res["_s"] = res.severity.map({s: i for i, s in enumerate(SEVERITIES)})
    return res.sort_values(["start"], ascending=False).drop(columns="_s").reset_index(drop=True)
