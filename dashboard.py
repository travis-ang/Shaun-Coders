"""
dashboard.py — NAISC Singtel 2026 Drift Intelligence Dashboard
Run: streamlit run dashboard.py
"""

import json
import math
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

REPORT_PATH = "report.json"

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Drift Intelligence Dashboard",
    page_icon="📊",
    layout="wide",
)

# ── Load report ───────────────────────────────────────────────────────────────

@st.cache_data
def load_report():
    if not os.path.exists(REPORT_PATH):
        return None
    with open(REPORT_PATH) as f:
        return json.load(f)

data = load_report()

if data is None:
    st.error("No report.json found. Run the pipeline first: `python ./src/main.py ...`")
    st.stop()

drift_report     = data.get("drift_report", {})
temporal_report  = data.get("temporal_report", {})
mv_report        = data.get("mv_report", {})
mitigation_log   = data.get("mitigation_log", {})
auprc_train      = data.get("auprc_train", 0)
auprc_test       = data.get("auprc_test", 0)
t_drift          = data.get("t_drift", 0)
t_mitigate       = data.get("t_mitigate", 0)

# ── Header ────────────────────────────────────────────────────────────────────

st.title("Drift Intelligence Dashboard")
st.caption("NAISC Singtel 2026 — Adaptive Drift Intelligence Challenge")

# ── Top metrics ───────────────────────────────────────────────────────────────

n_drifted  = sum(1 for v in drift_report.values() if v.get("drift"))
n_total    = len(drift_report)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Train AU-PRC",        f"{auprc_train:.4f}")
c2.metric("Test AU-PRC",         f"{auprc_test:.4f}", f"{auprc_test - auprc_train:+.4f}")
c3.metric("Drifted Features",    f"{n_drifted} / {n_total}")
c4.metric("Drift Detection (s)", f"{t_drift:.1f}s")
c5.metric("Mitigation (s)",      f"{t_mitigate:.1f}s")

st.divider()

# ── Tab layout ────────────────────────────────────────────────────────────────

tab0, tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Drift & Mitigation", "Feature Drift", "Multivariate", "Concept Drift",
    "Label & Volume", "Feature Importance"
])

# ══════════════════════════════════════════════════════════════════════════════
# Tab 0 — Drift Detection & Mitigation Summary
# ══════════════════════════════════════════════════════════════════════════════

with tab0:
    st.subheader("Drift Detection & Mitigation Summary")
    st.caption("One row per drifted feature — showing what was detected and how it was mitigated.")

    cbdt_drivers = {feat for feat, _ in mv_report.get("joint", {}).get("cbdt", {}).get("top_drift_drivers", [])}
    concept_drifted = bool(mv_report.get("concept", {}).get("concept_drift_detected"))
    cbdt_applied    = "__cbdt_density_ratio__" in mitigation_log
    temporal_applied = "__temporal_similarity__" in mitigation_log

    def _drift_type(col):
        if col in cbdt_drivers and concept_drifted: return "Concept + Multivariate"
        if col in cbdt_drivers: return "Multivariate"
        if concept_drifted:     return "Concept"
        return "Covariate"

    def _col_type(info):
        if "wasserstein" in info: return "Numeric"
        if "tvd" in info or "new_category_ratio" in info: return "Categorical"
        return "Numeric" if "numeric" in str(info.get("type","")).lower() else "Categorical"

    def _description(info):
        psi  = float(info.get("psi",  0.0) or 0.0)
        wass = float(info.get("wasserstein", 0.0) or 0.0)
        if "wasserstein" in info:
            if psi >= 0.25: return f"Severe mean/variance shift in test set (PSI={psi:.3f}, W={wass:.3f})"
            if psi >= 0.10: return f"Moderate distribution shift in test set (PSI={psi:.3f}, W={wass:.3f})"
            return f"Mild distribution shift in test set (PSI={psi:.3f}, W={wass:.3f})"
        if "tvd" in info:
            if info.get("majority_class_switch"): return f"Dominant category changed (TVD={info.get('tvd',0):.3f})"
            return f"Category proportions shifted (TVD={info.get('tvd',0):.3f})"
        if "new_category_ratio" in info:
            return f"New unseen categories in test ({info.get('new_category_ratio',0):.1%} of values)"
        return f"Distribution shifted ({info.get('severity','detected')})"

    def _mitigation(info, col):
        is_num = "wasserstein" in info
        psi    = float(info.get("psi", 0.0) or 0.0)
        parts  = []
        if is_num:
            parts.append("Proximity Reweighting (strong)" if psi >= 0.25 else "Proximity Reweighting")
        else:
            parts.append("Frequency Ratio Reweighting")
        if cbdt_applied:    parts.append("CBDT Density Ratio")
        if temporal_applied: parts.append("Temporal Reweighting")
        return " + ".join(parts[:2])

    drifted = {c: v for c, v in drift_report.items() if v.get("drift")}

    if drifted:
        rows = []
        for col, info in drifted.items():
            rows.append({
                "Feature":          col,
                "Column Type":      _col_type(info),
                "Drift Type":       _drift_type(col),
                "Drift Description": _description(info),
                "Drift Mitigation": _mitigation(info, col),
                "PSI":              round(float(info.get("psi", 0) or 0), 4),
                "Severity":         info.get("severity", ""),
            })
        df_mit = pd.DataFrame(rows).sort_values("PSI", ascending=False)

        # Colour-code severity
        def _sev_colour(sev):
            return {"very low": "🟢", "low": "🟡", "moderate": "🟠",
                    "high": "🔴", "severe": "🔴"}.get(sev, "⚪")

        df_mit[""] = df_mit["Severity"].map(_sev_colour)
        st.dataframe(
            df_mit[["", "Feature", "Column Type", "Drift Type", "Drift Description", "Drift Mitigation", "PSI", "Severity"]],
            use_container_width=True,
            height=min(600, 50 + len(df_mit) * 35),
        )

        st.divider()
        st.subheader("Global Mitigation Strategies Applied")
        global_keys = ["__cbdt_density_ratio__", "__temporal_similarity__",
                       "__concept_continuous_weight__", "__label_drift_correction__",
                       "__volume_drift_correction__", "__mv_drift_robust_features__",
                       "__missing_indicators__"]
        for k in global_keys:
            if k in mitigation_log:
                label = k.strip("_").replace("_", " ").title()
                st.markdown(f"**{label}:** {mitigation_log[k]}")
    else:
        st.success("No drift detected — no mitigation required.")

# ══════════════════════════════════════════════════════════════════════════════
# Tab 1 — Feature Drift
# ══════════════════════════════════════════════════════════════════════════════

with tab1:
    st.subheader("Feature-Level Drift (Train vs Test)")

    rows = []
    for col, info in drift_report.items():
        rows.append({
            "Feature":  col,
            "PSI":      round(float(info.get("psi", 0) or 0), 4),
            "p-value":  round(float(info.get("p_value", 1) or 1), 4),
            "Type":     info.get("type", ""),
            "Drifted":  bool(info.get("drift", False)),
            "Severity": info.get("severity", ""),
        })

    df = pd.DataFrame(rows).sort_values("PSI", ascending=False)

    col_l, col_r = st.columns([2, 1])

    with col_l:
        top_n = st.slider("Show top N features by PSI", 10, min(100, len(df)), 30)
        df_top = df.head(top_n)
        fig = px.bar(
            df_top, x="PSI", y="Feature", orientation="h",
            color="Drifted",
            color_discrete_map={True: "#e63946", False: "#457b9d"},
            title="Population Stability Index per Feature",
            height=max(400, top_n * 22),
        )
        fig.update_layout(yaxis={"autorange": "reversed"}, showlegend=True)
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.markdown("**Drift Summary Table**")
        st.dataframe(
            df[["Feature", "PSI", "p-value", "Severity", "Drifted"]],
            use_container_width=True, height=500,
        )

    # Severity breakdown
    st.subheader("Drift Severity Breakdown")
    sev_counts = df["Severity"].value_counts().reset_index()
    sev_counts.columns = ["Severity", "Count"]
    fig2 = px.pie(sev_counts, names="Severity", values="Count",
                  color_discrete_sequence=px.colors.sequential.RdBu,
                  title="Features by Drift Severity")
    st.plotly_chart(fig2, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# Tab 2 — Multivariate Drift
# ══════════════════════════════════════════════════════════════════════════════

with tab2:
    st.subheader("Multivariate Drift Analysis")

    joint = mv_report.get("joint", {})
    cbdt  = joint.get("cbdt", {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("CBDT AUROC",       f"{cbdt.get('auroc', 0):.4f}",
              help="Domain classifier AUROC — 0.5 = no drift, 1.0 = full drift")
    c2.metric("H-Divergence",     f"{cbdt.get('h_divergence', 0):.4f}")
    c3.metric("Overall Drift",    "Yes" if joint.get("overall_drift") else "No")
    c4.metric("Drift Vote Count", f"{joint.get('drift_vote_count', 0)} / 4")

    # Top drift drivers
    drivers = cbdt.get("top_drift_drivers", [])
    if drivers:
        st.subheader("Top CBDT Drift Drivers")
        df_drivers = pd.DataFrame(drivers, columns=["Feature", "Importance"])
        fig = px.bar(
            df_drivers, x="Importance", y="Feature", orientation="h",
            color="Importance", color_continuous_scale="Reds",
            title="Feature Importance in Train vs Test Classifier",
            height=max(300, len(df_drivers) * 28),
        )
        fig.update_layout(yaxis={"autorange": "reversed"})
        st.plotly_chart(fig, use_container_width=True)

    # Impact scores
    impact = mv_report.get("impact", {})
    if impact:
        st.subheader("Drift Impact Score (PSI × Feature Importance)")
        impact_rows = [
            {"Feature": k, "Impact": round(float(v.get("impact_score", 0) or 0), 4),
             "PSI": round(float(v.get("psi", 0) or 0), 4)}
            for k, v in impact.items()
        ]
        df_impact = pd.DataFrame(impact_rows).sort_values("Impact", ascending=False).head(20)
        fig = px.bar(
            df_impact, x="Impact", y="Feature", orientation="h",
            color="PSI", color_continuous_scale="Oranges",
            title="Top 20 Features by Drift Impact",
            height=500,
        )
        fig.update_layout(yaxis={"autorange": "reversed"})
        st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# Tab 3 — Concept Drift
# ══════════════════════════════════════════════════════════════════════════════

with tab3:
    st.subheader("Concept Drift — Monthly AU-PRC")

    concept     = mv_report.get("concept", {})
    month_auprc = concept.get("month_auprc", {})
    avg_auprc   = concept.get("avg_auprc")

    if month_auprc:
        df_concept = pd.DataFrame(
            list(month_auprc.items()), columns=["Month", "AU-PRC"]
        ).dropna()

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df_concept["Month"], y=df_concept["AU-PRC"],
            mode="lines+markers", name="Monthly AU-PRC",
            line=dict(color="#e63946", width=2),
            marker=dict(size=8),
        ))
        if avg_auprc:
            fig.add_hline(
                y=avg_auprc, line_dash="dash", line_color="gray",
                annotation_text=f"Avg: {avg_auprc:.4f}",
            )
            fig.add_hline(
                y=avg_auprc - 0.10, line_dash="dot", line_color="red",
                annotation_text="Drift threshold (avg - 0.10)",
            )
        fig.update_layout(
            title="Concept Drift: Model trained on month 1, evaluated on each subsequent month",
            xaxis_title="Month", yaxis_title="AU-PRC", height=400,
        )
        st.plotly_chart(fig, use_container_width=True)

        drifted_months = concept.get("drifted_months", {})
        if drifted_months:
            st.warning(f"Concept drift detected in {len(drifted_months)} month(s): {list(drifted_months.keys())}")
        else:
            st.success("No concept drift detected across months.")
    else:
        st.info("Concept drift data not available.")

# ══════════════════════════════════════════════════════════════════════════════
# Tab 4 — Label & Volume Drift
# ══════════════════════════════════════════════════════════════════════════════

with tab4:
    st.subheader("Monthly Label & Volume Drift")

    target        = mv_report.get("target", {})
    month_rates   = target.get("month_rates", {})
    month_counts  = target.get("month_counts", {})
    overall_churn = target.get("overall_churn_rate")
    flagged_label = target.get("flagged_months", {})
    flagged_vol   = target.get("flagged_volume_months", {})

    if month_rates:
        months = sorted(month_rates.keys())

        col_l, col_r = st.columns(2)

        with col_l:
            df_rates = pd.DataFrame({"Month": months, "Churn Rate": [month_rates[m] for m in months]})
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=df_rates["Month"], y=df_rates["Churn Rate"],
                marker_color=["#e63946" if m in flagged_label else "#457b9d" for m in months],
                name="Churn Rate",
            ))
            if overall_churn:
                fig.add_hline(y=overall_churn, line_dash="dash", line_color="gray",
                              annotation_text=f"Overall: {overall_churn:.4f}")
            fig.update_layout(title="Monthly Churn Rate", xaxis_title="Month",
                              yaxis_title="Churn Rate", height=350)
            st.plotly_chart(fig, use_container_width=True)

        with col_r:
            df_counts = pd.DataFrame({"Month": months, "Records": [month_counts.get(m, 0) for m in months]})
            avg_rec   = target.get("avg_records_per_month", 0)
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=df_counts["Month"], y=df_counts["Records"],
                marker_color=["#e63946" if m in flagged_vol else "#2a9d8f" for m in months],
                name="Record Count",
            ))
            if avg_rec:
                fig.add_hline(y=avg_rec, line_dash="dash", line_color="gray",
                              annotation_text=f"Avg: {avg_rec:.0f}")
            fig.update_layout(title="Monthly Record Volume", xaxis_title="Month",
                              yaxis_title="Record Count", height=350)
            st.plotly_chart(fig, use_container_width=True)

        if flagged_label:
            st.error(f"Label drift flagged in: {list(flagged_label.keys())}")
        if flagged_vol:
            st.warning(f"Volume drift flagged in: {list(flagged_vol.keys())}")
    else:
        st.info("Target drift data not available.")

# ══════════════════════════════════════════════════════════════════════════════
# Tab 5 — Monthly Feature Importance
# ══════════════════════════════════════════════════════════════════════════════

with tab5:
    st.subheader("Monthly Feature Importance Drift")

    fi           = mv_report.get("monthly_feature_importance", {})
    monthly_imps = fi.get("monthly_importances", {})
    top_features = fi.get("top_features", [])
    months_ord   = fi.get("ordered_months") or sorted(monthly_imps.keys())

    if monthly_imps and top_features:
        n_feat = st.slider("Number of features to show", 5, min(30, len(top_features)), 15)
        feats  = top_features[:n_feat]

        matrix = [[monthly_imps.get(m, {}).get(f, float("nan")) for m in months_ord] for f in feats]

        fig = go.Figure(data=go.Heatmap(
            z=matrix,
            x=months_ord,
            y=feats,
            colorscale="RdYlGn",
            text=[[f"{v:.2f}" if not math.isnan(v) else "" for v in row] for row in matrix],
            texttemplate="%{text}",
            colorbar=dict(title="Norm. Gain"),
        ))
        fig.update_layout(
            title="Normalised Feature Importance per Month (1.0 = top feature that month)",
            xaxis_title="Month", yaxis_title="Feature",
            height=max(400, n_feat * 30),
            yaxis={"autorange": "reversed"},
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Features with high variance across months have unstable importance — a signal of concept drift.")
    else:
        st.info("Monthly feature importance data not available.")
