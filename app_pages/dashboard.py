"""Security Operations Dashboard overview page."""

from __future__ import annotations

import streamlit as st

from src.state import (
    build_labeled_dataframe,
    get_detected_category_col,
    get_detected_severity_col,
)
from src.visualizations import (
    plot_category_distribution,
    plot_pca_clusters,
    plot_severity_distribution,
)

raw_df = st.session_state.raw_df
prep = st.session_state.prep_result
pca = st.session_state.pca_result
active = st.session_state.active_clustering

severity_col = get_detected_severity_col(raw_df)
category_col = get_detected_category_col(raw_df)

st.caption(
    "Unsupervised Machine Learning workspace for grouping recurring security alerts "
    "into actionable SOC review clusters using synthetic demonstration telemetry."
)

# Compute summary KPIs
total_alerts = len(raw_df)
missing_total = int(raw_df.isna().sum().sum())

if severity_col:
    sev_series = raw_df[severity_col].fillna("Unknown").astype(str)
    high_crit_count = int(sev_series.isin(["High", "Critical"]).sum())
    high_crit_pct = (high_crit_count / max(total_alerts, 1)) * 100.0
    sev_value = f"{high_crit_count:,}"
    sev_delta = f"{high_crit_pct:.1f}% High/Critical"
else:
    sev_value = "N/A"
    sev_delta = "No severity column"

if category_col:
    n_categories = int(raw_df[category_col].dropna().nunique())
    cat_delta = f"Column: {category_col}"
else:
    n_categories = len(raw_df.columns)
    cat_delta = "Dataset columns"

if active is not None:
    cluster_value = f"{active.n_clusters} clusters"
    cluster_delta = (
        f"{active.algorithm} · {active.n_noise} noise"
        if active.n_noise > 0
        else f"{active.algorithm}"
    )
    sil_value = f"{active.silhouette:.3f}" if active.silhouette is not None else "N/A"
    sil_delta = "Silhouette score"
else:
    cluster_value = "Pending"
    cluster_delta = "Run on Clustering page"
    sil_value = "N/A"
    sil_delta = "Awaiting model"

# KPI Row
kpi_cols = st.columns(4)
with kpi_cols[0]:
    st.metric(
        "Total alerts",
        f"{total_alerts:,}",
        delta=f"{missing_total} missing cells" if missing_total else "0 missing cells",
        delta_color="off",
        icon=":material/radar:",
        border=True,
        height="stretch",
    )
with kpi_cols[1]:
    st.metric(
        "High & critical alerts",
        sev_value,
        delta=sev_delta,
        delta_color="off",
        icon=":material/warning:",
        border=True,
        height="stretch",
    )
with kpi_cols[2]:
    st.metric(
        "Alert categories" if category_col else "Feature columns",
        f"{n_categories}",
        delta=cat_delta,
        delta_color="off",
        icon=":material/layers:",
        border=True,
        height="stretch",
    )
with kpi_cols[3]:
    st.metric(
        "Active clustering",
        cluster_value,
        delta=f"{cluster_delta} (Sil: {sil_value})",
        delta_color="off",
        icon=":material/hub:",
        border=True,
        height="stretch",
    )

st.space("small")

# Severity & Category distribution charts
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    with st.container(border=True):
        st.subheader("Alert severity distribution", icon=":material/bar_chart:")
        if severity_col:
            st.altair_chart(
                plot_severity_distribution(raw_df, severity_col),
                alt="Horizontal bar chart of alert counts grouped by severity level",
            )
        else:
            st.info(
                "No severity column detected in the active dataset. "
                "Map a severity column on the Dataset & preprocessing page.",
                icon=":material/info:",
            )

with chart_col2:
    with st.container(border=True):
        st.subheader("Alert category breakdown", icon=":material/schema:")
        if category_col:
            st.altair_chart(
                plot_category_distribution(raw_df, category_col),
                alt="Horizontal bar chart showing alert counts across security categories",
            )
        else:
            st.info(
                "No category column detected in the active dataset. "
                "Unsupervised clustering operates on behavioral telemetry regardless of labels.",
                icon=":material/info:",
            )

# PCA Snapshot + Quick Workflow Guide
snap_col, guide_col = st.columns([3, 2])

with snap_col:
    with st.container(border=True):
        st.subheader("2D PCA cluster landscape", icon=":material/scatter_plot:")
        if prep is not None and active is not None and pca is not None:
            labeled_df = build_labeled_dataframe(prep, active, pca)
            st.altair_chart(
                plot_pca_clusters(
                    labeled_df,
                    pca.explained_variance_ratio,
                    cluster_col="cluster_label",
                ),
                alt="2D PCA scatter projection of security alerts colored by active cluster assignment",
            )
            st.caption(
                f"Active model: {active.algorithm} | "
                f"Cumulative 2D PCA variance explained: {pca.cumulative_variance * 100:.1f}%"
            )
        else:
            st.info(
                "Run preprocessing and a clustering model to preview the 2D PCA cluster map.",
                icon=":material/hub:",
            )

with guide_col:
    with st.container(border=True):
        st.subheader("SOC review workflow", icon=":material/checklist:")
        st.markdown(
            """
1. **Dataset & preprocessing**: Inspect the synthetic alert dataset or upload a CSV file. Impute missing values, encode categories, and scale features.
2. **Clustering & PCA**: Tune **K-Means** (Elbow & Silhouette), **DBSCAN** (`eps` & `min_samples`), or **Hierarchical** (linkage & dendrogram) and inspect 2D PCA separation.
3. **Cluster profiles & reports**: Review severity breakdowns, dominant telemetry traits per cluster, and export labeled CSV reports for analyst triage.
            """
        )
        st.warning(
            "Demonstration mode uses synthetic alert telemetry only. "
            "No live SOC, SIEM, or NCIIPC systems are connected.",
            icon=":material/security:",
        )

# High-risk or sample alerts preview
with st.container(border=True):
    st.subheader("Alert telemetry sample", icon=":material/table_chart:")
    preview_df = raw_df.head(15)
    st.dataframe(
        preview_df,
        hide_index=True,
        alt="Preview of the first 15 security alerts in the active dataset",
    )
