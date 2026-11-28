"""Business A/B Testing & Experimentation Studio."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
import streamlit as st

from stats_engine import (
    compute_segment_breakdown,
    evaluate_verdict,
    generate_synthetic_experiment,
    two_proportion_z_test,
    welch_t_test,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "ab_experiment_data.csv"

st.set_page_config(
    page_title="A/B Testing & Experimentation Studio",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #0B0F19;
        color: #F3F4F6;
    }
    section[data-testid="stSidebar"] {
        background-color: #0F172A;
        border-right: 1px solid #1E293B;
    }
    .verdict-ship {
        background: linear-gradient(135deg, #064E3B 0%, #065F46 100%);
        border: 1px solid #10B981;
        border-radius: 14px;
        padding: 1.25rem 1.6rem;
        margin-bottom: 1.1rem;
    }
    .verdict-hold {
        background: linear-gradient(135deg, #451A03 0%, #78350F 100%);
        border: 1px solid #F59E0B;
        border-radius: 14px;
        padding: 1.25rem 1.6rem;
        margin-bottom: 1.1rem;
    }
    .verdict-kill {
        background: linear-gradient(135deg, #4C0519 0%, #881337 100%);
        border: 1px solid #F43F5E;
        border-radius: 14px;
        padding: 1.25rem 1.6rem;
        margin-bottom: 1.1rem;
    }
    .verdict-tag {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        opacity: 0.85;
    }
    .verdict-title {
        font-size: 2rem;
        font-weight: 800;
        margin: 0.15rem 0 0.35rem 0;
        color: #FFFFFF;
    }
    .verdict-desc {
        font-size: 0.95rem;
        color: #E5E7EB;
    }
    .kpi-card {
        background-color: #111827;
        border: 1px solid #1F2937;
        border-radius: 12px;
        padding: 0.95rem 1.2rem;
        margin-bottom: 0.75rem;
    }
    .kpi-label {
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #9CA3AF;
    }
    .kpi-val {
        font-size: 1.7rem;
        font-weight: 800;
        color: #F9FAFB;
        margin-top: 0.15rem;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #93C5FD;
        margin-top: 0.15rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar Controls: Simulator & CSV Uploader + Hypothesis Parameters
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🧪 Experiment Controls")
    data_source = st.radio(
        "Dataset Source",
        options=["Built-in 10k E-Commerce Simulator", "Upload Custom Experiment CSV"],
        index=0,
    )

    uploaded_csv = None
    sim_visitors = 10000
    sim_paradox = True
    sim_seed = 42

    if data_source == "Built-in 10k E-Commerce Simulator":
        sim_visitors = st.slider("Simulated Visitors", min_value=2000, max_value=30000, value=10000, step=1000)
        sim_paradox = st.toggle(
            "Inject Simpson's Paradox (Mobile Reversal)",
            value=True,
            help="Variant B wins overall via Desktop traffic mix, but loses on Mobile.",
        )
        if st.button("Regenerate ab_experiment_data.csv", use_container_width=True):
            st.session_state.sim_seed = int(st.session_state.get("sim_seed", 42)) + 1
        sim_seed = int(st.session_state.get("sim_seed", 42))
    else:
        uploaded_csv = st.file_uploader(
            "Upload CSV (user_id, group, device, converted, order_value, net_profit)",
            type=["csv"],
        )

    st.divider()
    st.markdown("### 📐 Hypothesis Thresholds")
    alpha = st.select_slider("Significance Level (α)", options=[0.01, 0.05, 0.10], value=0.05)
    min_power = st.slider("Target Statistical Power", min_value=0.70, max_value=0.95, value=0.80, step=0.05)

# Load or generate dataset
if data_source == "Upload Custom Experiment CSV" and uploaded_csv is not None:
    df = pd.read_csv(uploaded_csv)
    required_cols = {"user_id", "group", "device", "converted", "order_value", "net_profit"}
    missing = required_cols - set(df.columns)
    if missing:
        st.error(f"Uploaded CSV is missing required columns: {sorted(missing)}")
        st.stop()
else:
    df = generate_synthetic_experiment(
        n_visitors=sim_visitors,
        seed=sim_seed,
        simpsons_paradox=sim_paradox,
        save_path=DATA_PATH,
    )

with st.sidebar:
    st.download_button(
        label="Download ab_experiment_data.csv",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="ab_experiment_data.csv",
        mime="text/csv",
        use_container_width=True,
    )

# ---------------------------------------------------------------------------
# Run Statistical Hypothesis Engine
# ---------------------------------------------------------------------------
conv_res = two_proportion_z_test(df, alpha=alpha)
profit_res = welch_t_test(df, metric_col="net_profit", alpha=alpha)
segment_df = compute_segment_breakdown(
    df,
    overall_conv_diff=conv_res["abs_diff"],
    overall_profit_diff=profit_res["abs_diff"],
    segment_col="device",
    alpha=alpha,
)
verdict, verdict_reason = evaluate_verdict(conv_res, profit_res, segment_df, alpha=alpha, min_power=min_power)

# ---------------------------------------------------------------------------
# Executive Decision Board
# ---------------------------------------------------------------------------
st.title("Business A/B Testing & Experimentation Studio")

verdict_css = {
    "SHIP": "verdict-ship",
    "HOLD": "verdict-hold",
    "KILL": "verdict-kill",
}[verdict]

st.markdown(
    f"""
    <div class="{verdict_css}">
        <div class="verdict-tag">Executive Decision Board · α = {alpha:.2f} · Target Power = {min_power:.0%}</div>
        <div class="verdict-title">VERDICT: {verdict}</div>
        <div class="verdict-desc">{verdict_reason}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Top 4 KPI Cards
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Total Visitors</div>
            <div class="kpi-val">{len(df):,}</div>
            <div class="kpi-sub">Control_A: {conv_res['n_a']:,} | Variant_B: {conv_res['n_b']:,}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Conversion Rate Lift</div>
            <div class="kpi-val">{conv_res['rel_lift_pct']:+.2f}%</div>
            <div class="kpi-sub">Z = {conv_res['stat']:.2f} · p = {conv_res['p_value']:.4f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Net Profit / Visitor Lift</div>
            <div class="kpi-val">{profit_res['rel_lift_pct']:+.2f}%</div>
            <div class="kpi-sub">t = {profit_res['stat']:.2f} · p = {profit_res['p_value']:.4f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Statistical Power</div>
            <div class="kpi-val">{conv_res['power']:.1%}</div>
            <div class="kpi-sub">Profit Power: {profit_res['power']:.1%}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Statistical Hypothesis Engine Table
# ---------------------------------------------------------------------------
st.subheader("Statistical Hypothesis Engine (`scipy.stats`)")
summary_rows = [
    {
        "Metric": conv_res["metric"],
        "Statistical Test": conv_res["test_name"],
        "Control_A": f"{conv_res['val_a'] * 100:.2f}%",
        "Variant_B": f"{conv_res['val_b'] * 100:.2f}%",
        "Relative Lift %": f"{conv_res['rel_lift_pct']:+.2f}%",
        f"{int((1 - alpha) * 100)}% Confidence Interval": f"[{conv_res['ci_low'] * 100:+.2f} pp, {conv_res['ci_high'] * 100:+.2f} pp]",
        "p-value": f"{conv_res['p_value']:.5f}",
        "Power": f"{conv_res['power']:.1%}",
        "Significant": "Yes" if conv_res["significant"] else "No",
    },
    {
        "Metric": profit_res["metric"],
        "Statistical Test": profit_res["test_name"],
        "Control_A": f"${profit_res['val_a']:.2f}",
        "Variant_B": f"${profit_res['val_b']:.2f}",
        "Relative Lift %": f"{profit_res['rel_lift_pct']:+.2f}%",
        f"{int((1 - alpha) * 100)}% Confidence Interval": f"[${profit_res['ci_low']:+.2f}, ${profit_res['ci_high']:+.2f}]",
        "p-value": f"{profit_res['p_value']:.5f}",
        "Power": f"{profit_res['power']:.1%}",
        "Significant": "Yes" if profit_res["significant"] else "No",
    },
]
st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# Plotly Distribution & Confidence Interval Charts
# ---------------------------------------------------------------------------
st.subheader("Sampling Distributions & 95% Confidence Intervals")

fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=(
        "Conversion Rate Sampling Distribution (Control_A vs Variant_B)",
        "95% Confidence Interval of Conversion Lift (pp)",
    ),
)

se_a = np.sqrt(conv_res["val_a"] * (1 - conv_res["val_a"]) / conv_res["n_a"])
se_b = np.sqrt(conv_res["val_b"] * (1 - conv_res["val_b"]) / conv_res["n_b"])
x_min = min(conv_res["val_a"] - 4 * se_a, conv_res["val_b"] - 4 * se_b)
x_max = max(conv_res["val_a"] + 4 * se_a, conv_res["val_b"] + 4 * se_b)
x_grid = np.linspace(x_min, x_max, 300)

fig.add_trace(
    go.Scatter(
        x=x_grid * 100,
        y=stats.norm.pdf(x_grid, conv_res["val_a"], se_a),
        mode="lines",
        name="Control_A",
        line=dict(color="#60A5FA", width=2.5),
        fill="tozeroy",
        fillcolor="rgba(96, 165, 250, 0.18)",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=x_grid * 100,
        y=stats.norm.pdf(x_grid, conv_res["val_b"], se_b),
        mode="lines",
        name="Variant_B",
        line=dict(color="#34D399", width=2.5),
        fill="tozeroy",
        fillcolor="rgba(52, 211, 153, 0.18)",
    ),
    row=1,
    col=1,
)

diff_pp = conv_res["abs_diff"] * 100
err_plus = (conv_res["ci_high"] - conv_res["abs_diff"]) * 100
err_minus = (conv_res["abs_diff"] - conv_res["ci_low"]) * 100
fig.add_trace(
    go.Scatter(
        x=[diff_pp],
        y=["Overall Lift (pp)"],
        error_x=dict(type="data", symmetric=False, array=[err_plus], arrayminus=[err_minus], color="#FBBF24", thickness=3),
        mode="markers",
        marker=dict(size=14, color="#34D399" if diff_pp > 0 else "#F43F5E"),
        name="95% CI",
    ),
    row=1,
    col=2,
)
fig.add_vline(x=0, line_dash="dash", line_color="#9CA3AF", row=1, col=2)

fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="#111827",
    plot_bgcolor="#111827",
    height=380,
    margin=dict(l=20, r=20, t=45, b=25),
    legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1),
)
fig.update_xaxes(title_text="Conversion Rate (%)", row=1, col=1)
fig.update_xaxes(title_text="Lift (Percentage Points)", row=1, col=2)
st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
# Device / Segment Breakdown & Simpson's Paradox Detector
# ---------------------------------------------------------------------------
st.subheader("Device / Segment Breakdown & Simpson's Paradox Detector")

if not segment_df.empty:
    seg_fig = go.Figure()
    seg_fig.add_trace(
        go.Bar(
            name="Control_A",
            x=segment_df["Segment"],
            y=segment_df["Conv_A_%"],
            marker_color="#60A5FA",
        )
    )
    seg_fig.add_trace(
        go.Bar(
            name="Variant_B",
            x=segment_df["Segment"],
            y=segment_df["Conv_B_%"],
            marker_color="#34D399",
        )
    )
    seg_fig.update_layout(
        barmode="group",
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        height=310,
        title="Conversion Rate (%) by Device Segment",
        yaxis_title="Conversion Rate (%)",
        margin=dict(l=20, r=20, t=45, b=20),
    )
    st.plotly_chart(seg_fig, use_container_width=True)
    st.dataframe(segment_df, use_container_width=True, hide_index=True)

with st.expander("Preview Raw Experiment Data (first 100 rows)"):
    st.dataframe(df.head(100), use_container_width=True, hide_index=True)
