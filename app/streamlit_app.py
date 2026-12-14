"""NetPulse AI dashboard.  Run:  streamlit run app/streamlit_app.py"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from netpulse import config as C
from netpulse.alerts.rules import SEVERITIES, generate_alerts
from netpulse.explain import explain_row, make_explainer, sentence
from netpulse.models import classification, prediction
from netpulse.pipeline import build_dataset, fit_and_score
from netpulse.storage import load_alerts, save_alerts

HORIZON, STEP_MIN = 2, 5
COND_COLOR = {"Good": "#2a9d6f", "Fair": "#e0a526", "Poor": "#d64545"}
SEV_ICON = {"Critical": "🔴", "Warning": "🟠", "Info": "🔵"}
LINE = "#3b6fd4"

st.set_page_config(page_title="NetPulse AI", page_icon="📡", layout="wide")


@st.cache_resource(show_spinner="Cleaning data and training models…")
def run(source, stamp, label_mode, start):
    df = build_dataset(source, horizon=HORIZON, label_mode=label_mode, start=start)
    scored, models = fit_and_score(df, horizon=HORIZON)
    return scored, models, make_explainer(models["prediction"])


def fig_layout(fig, h=340):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.1))
    return fig


# ---------------------------------------------------------------- sidebar
st.sidebar.title("📡 NetPulse AI")
source = st.sidebar.radio("Data source", ["synthetic", "ping"], format_func=lambda s: {
    "synthetic": "Synthetic (development demo)", "ping": "Real measurements (my collector)"}[s])
period_choice = st.sidebar.radio("Period shown", ["Unseen test period", "Validation + test", "All data"],
                                 help="Models learn from the oldest 70%. 'Unseen' = data they never saw (honest results).")
label_mode, start = "absolute", None
if source == "ping":
    label_mode = st.sidebar.radio("Condition labels", ["relative", "absolute"], format_func=lambda s: {
        "relative": "Relative to this network's normal", "absolute": "Fixed thresholds (50 / 120 ms)"}[s])
    start = st.sidebar.text_input("Use data from (YYYY-MM-DD, optional)", "").strip() or None
sev_filter = st.sidebar.multiselect("Alert severity", SEVERITIES[::-1], default=["Critical", "Warning"])

stamp = 0
if source == "ping" and (C.RAW_DIR / "ping_log.csv").exists():
    stamp = (C.RAW_DIR / "ping_log.csv").stat().st_mtime // 300     # refresh at most every 5 min
try:
    data, models, explainer = run(source, stamp, label_mode, start)
except (FileNotFoundError, ValueError) as e:
    st.title("NetPulse AI")
    st.warning(str(e))
    st.stop()

if source == "synthetic":
    st.sidebar.warning("Synthetic data: for testing the system only. Not real network behaviour.")

periods = {"Unseen test period": ["test"], "Validation + test": ["val", "test"], "All data": ["train", "val", "test", "gap"]}
df = data[data.period.isin(periods[period_choice])].reset_index(drop=True)
alerts = generate_alerts(df, step_minutes=STEP_MIN)
shown = alerts[alerts.severity.isin(sev_filter)] if len(alerts) else alerts
last = df.iloc[-1]

st.title("Network Intelligence Dashboard")
st.caption(f"Poor = latency above {df.poor_latency_thr.iloc[0]:.0f} ms or loss above {C.FAIR_MAX_LOSS:.0f}% · {len(df):,} readings · {df.timestamp.min():%d %b %H:%M} → {df.timestamp.max():%d %b %H:%M} · "
           f"forecasts look {HORIZON * STEP_MIN} minutes ahead")
if period_choice == "All data":
    st.info("'All data' includes the training period, where model results look better than they really are.")

tabs = st.tabs(["Overview", "Forecast", "Anomalies", "Risk & condition", "Alerts", "History"])

# ---------------------------------------------------------------- Overview
with tabs[0]:
    c = st.columns(5)
    c[0].metric("Condition now", last.condition)
    c[1].metric("Latency", f"{last.latency_ms:.0f} ms")
    c[2].metric("Packet loss", f"{last.packet_loss_pct:.1f} %")
    c[3].metric(f"Forecast +{HORIZON * STEP_MIN} min", f"{last.pred_latency:.0f} ms", f"{last.pred_latency - last.latency_ms:+.0f} ms", delta_color="inverse")
    c[4].metric("Degradation risk", f"{last.risk_poor * 100:.0f} %")

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.06)
    fig.add_trace(go.Scatter(x=df.timestamp, y=df.latency_ms, name="Latency (ms)", line=dict(color=LINE, width=1.5)), 1, 1)
    an = df[df.anomaly == 1]
    fig.add_trace(go.Scatter(x=an.timestamp, y=an.latency_ms, mode="markers", name="Anomaly",
                             marker=dict(color=COND_COLOR["Poor"], size=7, symbol="x")), 1, 1)
    fig.add_hline(y=float(df.poor_latency_thr.iloc[0]), line_dash="dot", line_color=COND_COLOR["Poor"], annotation_text="Poor above", row=1, col=1)
    fig.add_trace(go.Scatter(x=df.timestamp, y=df.packet_loss_pct, name="Packet loss (%)", line=dict(color="#8a5cd1", width=1.2)), 2, 1)
    fig.update_yaxes(title_text="ms", row=1, col=1)
    fig.update_yaxes(title_text="%", row=2, col=1)
    st.plotly_chart(fig_layout(fig, 460), use_container_width=True)

    active = shown[shown.severity == "Critical"].head(3) if len(shown) else shown
    st.subheader("Latest critical alerts")
    if len(active):
        for _, a in active.iterrows():
            st.error(f"**{a.type}**, {a.start:%d %b %H:%M}: {a.detail}\n\n➡ {a.recommendation}", icon="🚨")
    else:
        st.success("No critical alerts in this period.")

# ---------------------------------------------------------------- Forecast
with tabs[1]:
    st.subheader("Predicted vs actual latency")
    ok = df.dropna(subset=["target_latency_next"])
    when = ok.timestamp + pd.Timedelta(minutes=HORIZON * STEP_MIN)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=when, y=ok.target_latency_next, name="Actual", line=dict(color="#7a8699", width=1.5)))
    fig.add_trace(go.Scatter(x=when, y=ok.pred_latency, name="Random Forest forecast", line=dict(color=LINE, width=1.5)))
    fig.update_yaxes(title_text="Latency (ms)")
    st.plotly_chart(fig_layout(fig, 380), use_container_width=True)
    y, naive, rf = ok.target_latency_next, ok.latency_ms, ok.pred_latency
    m = pd.DataFrame({"Model": ["Naive (latency now)", "Random Forest"],
                      "MAE (ms)": [np.mean(np.abs(y - naive)), np.mean(np.abs(y - rf))],
                      "RMSE (ms)": [np.sqrt(np.mean((y - naive) ** 2)), np.sqrt(np.mean((y - rf) ** 2))]}).round(2)
    st.dataframe(m, hide_index=True, use_container_width=True)
    st.caption("Lower is better. A model is only useful if it beats the naive 'nothing changes' guess.")

    st.subheader("Why this forecast?")
    stamps = df.timestamp.dt.strftime("%d %b %H:%M")
    pick = st.selectbox("Reading to explain", list(range(len(df)))[::-1], index=0,
                        format_func=lambda i: f"{stamps[i]}: forecast {df.pred_latency[i]:.0f} ms")
    top, base = explain_row(models["prediction"], explainer, df.iloc[[pick]], k=5)
    if explainer is None:
        st.info("SHAP is not available here, so the explanation cannot be shown.")
    else:
        e1, e2 = st.columns([3, 2])
        fx = go.Figure(go.Bar(x=top.contribution_ms[::-1], y=top.meaning[::-1], orientation="h",
                              marker_color=[COND_COLOR["Poor"] if v > 0 else COND_COLOR["Good"] for v in top.contribution_ms[::-1]]))
        fx.add_vline(x=0, line_color="#8a94a6")
        fx.update_xaxes(title_text="Effect on the forecast (ms): red raises it, green lowers it")
        e1.plotly_chart(fig_layout(fx, 300), use_container_width=True)
        for _, r in top.iterrows():
            e2.markdown(f"- {sentence(r)}")
        e2.caption(f"The model's average forecast is {base:.0f} ms. This reading's forecast is {df.pred_latency[pick]:.0f} ms. "
                   "The drivers add up to the difference.")

# ---------------------------------------------------------------- Anomalies
with tabs[2]:
    st.subheader("Unusual network behaviour (Isolation Forest)")
    c1, c2 = st.columns([3, 2])
    fig = go.Figure()
    for flag, name, col in [(0, "Normal", "#9aa8bf"), (1, "Anomaly", COND_COLOR["Poor"])]:
        s = df[df.anomaly == flag]
        fig.add_trace(go.Scatter(x=s.latency_ms, y=s.packet_loss_pct, mode="markers", name=name,
                                 marker=dict(color=col, size=6 if flag else 4, opacity=0.9 if flag else 0.45)))
    fig.update_xaxes(title_text="Latency (ms)")
    fig.update_yaxes(title_text="Packet loss (%)")
    c1.plotly_chart(fig_layout(fig, 380), use_container_width=True)
    c2.metric("Flagged moments", f"{int(df.anomaly.sum())}", f"{df.anomaly.mean() * 100:.1f}% of readings", delta_color="off")
    top = df[df.anomaly == 1].nlargest(8, "anomaly_score")[["timestamp", "latency_ms", "jitter_ms", "packet_loss_pct", "anomaly_score"]]
    c2.dataframe(top.round({"latency_ms": 1, "jitter_ms": 1, "packet_loss_pct": 1, "anomaly_score": 3}), hide_index=True, use_container_width=True)
    if C.ANOMALY_LABEL in df and df[C.ANOMALY_LABEL].nunique() > 1:
        tp = int(((df.anomaly == 1) & (df[C.ANOMALY_LABEL] == 1)).sum())
        st.caption(f"Synthetic data has known anomalies: {tp} of {int(df[C.ANOMALY_LABEL].sum())} were caught.")

# ---------------------------------------------------------------- Risk & condition
with tabs[3]:
    st.subheader("Degradation risk")
    fig = go.Figure(go.Scatter(x=df.timestamp, y=df.risk_poor * 100, fill="tozeroy", line=dict(color=COND_COLOR["Poor"], width=1.2), name="Risk of Poor (%)"))
    fig.add_hline(y=50, line_dash="dot", annotation_text="Warning"); fig.add_hline(y=80, line_dash="dot", annotation_text="Critical")
    fig.update_yaxes(title_text="Chance of Poor quality in 10 min (%)", range=[0, 100])
    st.plotly_chart(fig_layout(fig, 300), use_container_width=True)

    c1, c2 = st.columns(2)
    mix = df.condition.value_counts(normalize=True).reindex(["Good", "Fair", "Poor"]).fillna(0) * 100
    f = go.Figure(go.Bar(x=mix.index, y=mix.values, marker_color=[COND_COLOR[k] for k in mix.index]))
    f.update_yaxes(title_text="% of time")
    c1.markdown("**How often each condition occurred**")
    c1.plotly_chart(fig_layout(f, 300), use_container_width=True)

    ok = df.dropna(subset=["target_condition_next"])
    cm = pd.crosstab(ok.target_condition_next, ok.pred_condition).reindex(index=classification.LABELS, columns=classification.LABELS, fill_value=0)
    f = go.Figure(go.Heatmap(z=cm.values, x=cm.columns, y=cm.index, colorscale="Blues", text=cm.values, texttemplate="%{text}", showscale=False))
    f.update_xaxes(title_text="Predicted"); f.update_yaxes(title_text="Actual", autorange="reversed")
    c2.markdown("**Predicted vs actual condition (10 min ahead)**")
    c2.plotly_chart(fig_layout(f, 300), use_container_width=True)
    acc = (ok.target_condition_next == ok.pred_condition).mean()
    base = (ok.target_condition_next == ok.condition).mean()
    st.caption(f"Accuracy {acc * 100:.1f}% (naive 'same as now': {base * 100:.1f}%).")

# ---------------------------------------------------------------- Alerts
with tabs[4]:
    st.subheader("Alerts and recommendations")
    if len(shown):
        view = shown.copy()
        view.insert(0, "", view.severity.map(SEV_ICON))
        view["start"], view["end"] = view.start.dt.strftime("%d %b %H:%M"), view.end.dt.strftime("%H:%M")
        st.dataframe(view[["", "severity", "type", "start", "end", "detail", "recommendation"]], hide_index=True,
                     use_container_width=True, column_config={"recommendation": st.column_config.TextColumn(width="large")})
        c1, c2 = st.columns(2)
        c1.download_button("Download alerts (CSV)", shown.to_csv(index=False), "netpulse_alerts.csv", "text/csv")
        if c2.button("Save alerts to database"):
            st.success(f"Saved {save_alerts(alerts, source)} alerts to SQLite.")
    else:
        st.success("No alerts match the selected severities.")
    st.caption("Consecutive warnings of the same kind are merged into a single alert so administrators aren't flooded.")

# ---------------------------------------------------------------- History
with tabs[5]:
    st.subheader("Historical performance")
    d = df.assign(hour=df.timestamp.dt.hour, day=df.timestamp.dt.date)
    c1, c2 = st.columns(2)
    hr = d.groupby("hour").latency_ms.mean()
    f = go.Figure(go.Bar(x=hr.index, y=hr.values, marker_color=LINE))
    f.update_xaxes(title_text="Hour of day", dtick=2); f.update_yaxes(title_text="Mean latency (ms)")
    c1.markdown("**Busiest hours**"); c1.plotly_chart(fig_layout(f, 300), use_container_width=True)
    dy = d.groupby("day").latency_ms.agg(["mean", lambda s: s.quantile(0.95)]); dy.columns = ["Mean", "95th percentile"]
    f = go.Figure([go.Scatter(x=dy.index, y=dy[c], name=c, mode="lines+markers") for c in dy.columns])
    f.update_yaxes(title_text="Latency (ms)")
    c2.markdown("**Daily latency**"); c2.plotly_chart(fig_layout(f, 300), use_container_width=True)
    saved = load_alerts(source)
    st.markdown(f"**Saved alert history:** {len(saved)} alerts in the database.")
    if len(saved):
        st.dataframe(saved.head(50), hide_index=True, use_container_width=True)
