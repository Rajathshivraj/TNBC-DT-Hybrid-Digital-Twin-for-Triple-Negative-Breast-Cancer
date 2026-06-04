"""
dashboard/app.py
================
TNBC Digital Twin Streamlit dashboard.
Run: streamlit run dashboard/app.py
"""

import sys
import os
import json

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import joblib

# ── Page & theme ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TNBC Digital Twin",
    layout="wide",
    page_icon="🧬",
    initial_sidebar_state="expanded",
)

# Custom styling (less bland)
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,600;0,9..40,700;1,9..40,400&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 1.5rem 1.75rem;
        border-radius: 12px;
        margin-bottom: 1.25rem;
        border-left: 5px solid #e94560;
        box-shadow: 0 8px 32px rgba(15, 52, 96, 0.35);
    }
    .main-header h1 { color: #eaeaea !important; margin: 0; font-size: 1.75rem; }
    .main-header p { color: #a8b2d1 !important; margin: 0.5rem 0 0 0; font-size: 1rem; }
    div[data-testid="stMetric"] {
        background: linear-gradient(180deg, #1e2a3a 0%, #152028 100%);
        border: 1px solid #2d3f54;
        border-radius: 10px;
        padding: 0.75rem;
    }
    div[data-testid="stMetric"] label { color: #8fa3bf !important; }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #e94560 !important; }
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class="main-header">
    <h1>🧬 TNBC-DT · Digital Twin Chemotherapy Response</h1>
    <p>Personalized neoadjuvant chemotherapy (NAC) response prediction for Triple-Negative Breast Cancer</p>
</div>
""",
    unsafe_allow_html=True,
)

# ── Helpers ───────────────────────────────────────────────────────────────────
def load_gene_csv(uploaded) -> pd.Series:
    """Load gene expression as Series indexed by gene symbol."""
    raw = pd.read_csv(uploaded)
    if raw.shape[1] >= 2:
        c0, c1 = raw.columns[0], raw.columns[1]
        if str(c0).lower() in ("gene", "genes", "symbol", "id"):
            return pd.Series(raw[c1].values, index=raw[c0].astype(str))
    return pd.read_csv(uploaded, index_col=0).squeeze()


def load_cohort_stats():
    """Labels + batch for overview charts."""
    try:
        labels = pd.read_csv("data/processed/labels_aligned.csv", index_col=0).squeeze()
        batch = pd.read_csv("data/processed/batch_aligned.csv", index_col=0).squeeze()
        return labels, batch
    except Exception:
        return None, None


def load_phase3_summary():
    try:
        with open("outputs/results/phase3_ablation.json") as f:
            return json.load(f)
    except Exception:
        return None


SUBTYPE_MAP = {"BL1": 0, "BL2": 1, "M": 2, "MSL": 3, "IM": 4, "LAR": 5}
VARIANT_LABELS = {
    "genomic_only": "Genomic only",
    "mechanistic_only": "Mechanistic only",
    "genomic_plus_mech": "Genomic + Mech",
    "full": "Full model",
}

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Patient profile")
    age = st.slider("Age", 25, 75, 45)
    tumour_size = st.slider("Tumour size (cm)", 0.5, 10.0, 3.0, 0.1)
    nodal_status = st.selectbox("Nodal status", ["N0", "N1", "N2", "N3"])
    tnbc_subtype = st.selectbox("TNBC subtype (Lehmann)", ["BL1", "BL2", "M", "MSL", "IM", "LAR"])
    gene_file = st.file_uploader("Upload gene expression (CSV)", type=["csv"])
    st.caption("Format: `gene, expression` or gene as row index.")

# ── Tabs: Overview always useful ─────────────────────────────────────────────
tab_overview, tab_model, tab_predict = st.tabs(["📊 Cohort & model", "📈 Ablation metrics", "🔬 Prediction"])

with tab_overview:
    labels, batch = load_cohort_stats()
    if labels is not None:
        c1, c2 = st.columns(2)
        n = len(labels)
        n_pcr = int((labels == 1).sum())
        n_rd = n - n_pcr
        with c1:
            fig_pie = go.Figure(
                data=[
                    go.Pie(
                        labels=["pCR (responder)", "RD (non-responder)"],
                        values=[n_pcr, n_rd],
                        hole=0.45,
                        marker=dict(colors=["#2ecc71", "#e74c3c"], line=dict(color="#1a1a2e", width=2)),
                        textinfo="label+percent",
                        textfont=dict(size=14),
                    )
                ]
            )
            fig_pie.update_layout(
                title=dict(text=f"Cohort outcome distribution (N={n})", font=dict(size=16)),
                showlegend=True,
                height=400,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#eaeaea"),
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        with c2:
            if batch is not None and len(batch) == len(labels):
                ds = pd.DataFrame({"dataset": batch.values, "outcome": labels.values})
                counts = ds.groupby(["dataset", "outcome"]).size().unstack(fill_value=0)
                for col in (0, 1):
                    if col not in counts.columns:
                        counts[col] = 0
                counts = counts[[0, 1]]
                fig_bar = go.Figure(
                    data=[
                        go.Bar(name="RD", x=counts.index, y=counts[0], marker_color="#e74c3c"),
                        go.Bar(name="pCR", x=counts.index, y=counts[1], marker_color="#2ecc71"),
                    ]
                )
                fig_bar.update_layout(
                    barmode="stack",
                    title="Samples by dataset & outcome",
                    height=400,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#ccc"),
                    xaxis=dict(gridcolor="#333"),
                    yaxis=dict(gridcolor="#333"),
                )
                st.plotly_chart(fig_bar, use_container_width=True)
            else:
                st.info("Batch metadata not aligned with labels — dataset bar chart skipped.")
        st.metric("pCR rate in cohort", f"{100 * n_pcr / n:.1f}%")
    else:
        st.warning("Run Phase 1 to generate `labels_aligned.csv` for cohort charts.")

with tab_model:
    res = load_phase3_summary()
    if res:
        rows = []
        for k in ["genomic_only", "mechanistic_only", "genomic_plus_mech", "full"]:
            if k in res and isinstance(res[k], dict) and "mean_auc" in res[k]:
                r = res[k]
                rows.append(
                    {
                        "Model": VARIANT_LABELS.get(k, k),
                        "AUC": r["mean_auc"],
                        "CI low": r.get("ci_lower"),
                        "CI high": r.get("ci_upper"),
                        "Brier": r.get("brier"),
                    }
                )
        dfm = pd.DataFrame(rows)
        if not dfm.empty:
            c1, c2 = st.columns(2)
            with c1:
                fig_auc = px.bar(
                    dfm,
                    x="Model",
                    y="AUC",
                    color="AUC",
                    color_continuous_scale="RdYlGn",
                    text_auto=".3f",
                    title="Ablation study — mean AUC (OOF)",
                )
                fig_auc.update_layout(
                    height=380,
                    showlegend=False,
                    yaxis_range=[0, 1],
                    paper_bgcolor="rgba(26,26,46,0.5)",
                    plot_bgcolor="rgba(22,33,62,0.3)",
                    font=dict(color="#eaeaea"),
                )
                fig_auc.update_traces(textfont_size=12)
                st.plotly_chart(fig_auc, use_container_width=True)
            with c2:
                # Donut: relative AUC (normalized) — visual comparison only
                aucs = dfm["AUC"].values
                labels_m = dfm["Model"].tolist()
                fig_don = go.Figure(
                    data=[
                        go.Pie(
                            labels=labels_m,
                            values=np.maximum(aucs - 0.5, 0.01),
                            hole=0.5,
                            marker=dict(line=dict(color="#1a1a2e", width=1)),
                        )
                    ]
                )
                fig_don.update_layout(
                    title="Relative model performance (excess over chance)",
                    height=380,
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#eaeaea"),
                    showlegend=True,
                    legend=dict(font=dict(size=10)),
                )
                st.plotly_chart(fig_don, use_container_width=True)
        if "delong_pvalue" in res:
            st.info(f"DeLong test (full vs genomic-only): **p = {res['delong_pvalue']:.4f}**")
    else:
        st.info("Run `python run_phase3.py` to generate `outputs/results/phase3_ablation.json`.")

with tab_predict:
    if gene_file is None:
        st.info("Upload a gene expression CSV in the sidebar to run the digital twin.")
        st.markdown(
            """
**Expected format**
- Columns `gene`, `expression`, **or** gene symbols as the first column (index) and values in the second column.
- Use the sample: `outputs/samples/sample_gene_expression_test.csv`
"""
        )
    else:
        try:
            vec = load_gene_csv(gene_file)
            if vec.ndim > 1:
                vec = vec.iloc[:, 0]
            vec = vec.astype(float)

            model = joblib.load("outputs/results/best_model.pkl")
            genes = pd.read_csv("data/processed/100_gene_signature.csv")["gene"].tolist()
            from fusion.digital_twin import TNBCDigitalTwin

            twin = TNBCDigitalTwin(model, gene_names=genes)
            common = [g for g in genes if g in vec.index]
            if len(common) < 50:
                st.error(f"Need gene symbols aligned to signature. Matched **{len(common)}/100** genes.")
            else:
                vals = vec.reindex(genes).fillna(0).values
                result = twin.predict_baseline(vals, tnbc_subtype=SUBTYPE_MAP[tnbc_subtype])
                prob = result["pCR_probability"]
                ml_p = result.get("ml_probability")
                mech_p = result.get("mechanistic_probability")

                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    st.metric("Fused pCR probability", f"{prob:.1%}")
                with m2:
                    st.metric("ML (genomic+mech) score", f"{ml_p:.1%}" if ml_p is not None else "—")
                with m3:
                    st.metric("Mechanistic score", f"{mech_p:.1%}" if mech_p is not None else "—")
                with m4:
                    st.markdown("**Clinical note**")
                    st.caption(result.get("recommendation", "—"))

                pc1, pc2 = st.columns(2)
                with pc1:
                    # Outcome probability pie
                    fig_out = go.Figure(
                        data=[
                            go.Pie(
                                labels=["Predicted pCR", "Predicted residual disease"],
                                values=[prob, 1 - prob],
                                hole=0.55,
                                marker=dict(colors=["#27ae60", "#c0392b"], line=dict(color="#1a1a2e", width=2)),
                                textinfo="label+percent",
                            )
                        ]
                    )
                    fig_out.update_layout(
                        title="Predicted outcome split",
                        height=360,
                        paper_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#eaeaea"),
                    )
                    st.plotly_chart(fig_out, use_container_width=True)
                with pc2:
                    if mech_p is not None and ml_p is not None:
                        # Fusion weights (informational 65/35 blend)
                        w_ml, w_m = 0.65, 0.35
                        fig_fuse = go.Figure(
                            data=[
                                go.Pie(
                                    labels=["ML pathway (65%)", "Mechanistic pathway (35%)"],
                                    values=[w_ml, w_m],
                                    hole=0.6,
                                    marker=dict(colors=["#3498db", "#9b59b6"], line=dict(color="#1a1a2e", width=2)),
                                    textinfo="label+percent",
                                )
                            ]
                        )
                        fig_fuse.update_layout(
                            title="Fusion weights (digital twin)",
                            height=360,
                            paper_bgcolor="rgba(0,0,0,0)",
                            font=dict(color="#eaeaea"),
                        )
                        st.plotly_chart(fig_fuse, use_container_width=True)
                    else:
                        st.caption("Full feature path: fusion chart N/A (single ML score).")

                if result.get("tumour_trajectory"):
                    st.subheader("Simulated tumour volume (Gompertz + AC-T PK/PD)")
                    traj = result["tumour_trajectory"]
                    days = [p[0] for p in traj]
                    vols = [p[1] for p in traj]
                    fig = go.Figure()
                    fig.add_trace(
                        go.Scatter(
                            x=days,
                            y=vols,
                            mode="lines",
                            fill="tozeroy",
                            fillcolor="rgba(233,69,96,0.15)",
                            line=dict(color="#e94560", width=3),
                            name="Volume",
                        )
                    )
                    for day in [0, 21, 42, 63, 84, 105, 126, 147]:
                        fig.add_vline(x=day, line_dash="dash", line_color="rgba(255,255,255,0.25)", opacity=0.8)
                    fig.update_layout(
                        xaxis_title="Days",
                        yaxis_title="Tumour volume (mm³)",
                        height=400,
                        paper_bgcolor="rgba(26,26,46,0.3)",
                        plot_bgcolor="rgba(22,33,62,0.2)",
                        font=dict(color="#eaeaea"),
                        xaxis=dict(gridcolor="#333"),
                        yaxis=dict(gridcolor="#333"),
                    )
                    st.plotly_chart(fig, use_container_width=True)

                if result.get("growth_rate") is not None:
                    g1, g2 = st.columns(2)
                    with g1:
                        st.metric("Estimated growth rate r", f"{result['growth_rate']:.4f}")
                    with g2:
                        if result.get("V_at_cycle2") is not None:
                            st.metric("Volume at cycle 2 (approx.)", f"{result['V_at_cycle2']:.0f} mm³")
        except Exception as e:
            st.error(f"Error: {e}")
            import traceback

            st.code(traceback.format_exc())
