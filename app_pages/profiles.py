"""Cluster profiles, alert severity distribution, statistics, and CSV reports page."""

from __future__ import annotations

import streamlit as st

from src.clustering import build_cluster_profiles, compute_pca_projection, run_kmeans
from src.state import (
    build_labeled_dataframe,
    get_detected_category_col,
    get_detected_severity_col,
    set_active_clustering,
)
from src.visualizations import (
    plot_cluster_feature_heatmap,
    plot_cluster_severity_distribution,
)

prep = st.session_state.get("prep_result")
if prep is None:
    st.warning(
        "No preprocessed dataset is ready. Please run preprocessing on the Dataset & preprocessing page.",
        title="Preprocessing required",
        icon=":material/warning:",
    )
    st.stop()

active = st.session_state.get("active_clustering")
if active is None:
    st.info(
        "No clustering run is active yet. Run an algorithm on Clustering & PCA, or launch a baseline K-Means model below.",
        title="Clustering model needed",
        icon=":material/hub:",
    )
    if st.button(
        "Run baseline K-Means (k=5)",
        type="primary",
        icon=":material/auto_awesome:",
        key="btn_profiles_baseline_kmeans",
    ):
        k_default = min(5, max(2, len(prep.X_processed) - 1))
        set_active_clustering(run_kmeans(prep.X_processed, n_clusters=k_default))
        st.rerun()
    st.stop()

pca_res = st.session_state.get("pca_result")
if pca_res is None:
    pca_res = compute_pca_projection(prep.X_processed, prep.feature_names)
    st.session_state.pca_result = pca_res

labeled_df = build_labeled_dataframe(prep, active, pca_res)
severity_col = get_detected_severity_col(labeled_df)
category_col = get_detected_category_col(labeled_df)

st.caption(
    f"Active model: **{active.algorithm}** | "
    f"Clusters: **{active.n_clusters}** | "
    f"Noise outliers: **{active.n_noise}** | "
    f"Silhouette: **{active.silhouette:.3f}**"
    if active.silhouette is not None
    else f"Active model: **{active.algorithm}** | Clusters: **{active.n_clusters}** | Noise outliers: **{active.n_noise}**"
)

# Build cluster profile statistics
profiles_df, zscores_df = build_cluster_profiles(
    labeled_df,
    cluster_id_col="cluster_id",
    numeric_cols=prep.numeric_features,
    severity_col=severity_col,
    category_col=category_col,
)

# 1. Cluster Profiles Summary Table
with st.container(border=True):
    st.subheader("Cluster triage profiles & summary statistics", icon=":material/analytics:")
    st.dataframe(
        profiles_df,
        hide_index=True,
        column_config={
            "share_pct": st.column_config.NumberColumn("Share %", format="%.1f%%"),
            "high_critical_pct": st.column_config.ProgressColumn(
                "High/Critical %", min_value=0, max_value=100, format="%.1f%%"
            ),
        },
        alt="Cluster summary statistics showing alert counts, severity share, feature averages, and triage signatures",
    )

# 2. Severity Distribution & Feature Profile Heatmap
vis_col1, vis_col2 = st.columns(2)

with vis_col1:
    with st.container(border=True):
        st.subheader("Alert severity distribution by cluster", icon=":material/bar_chart:")
        if severity_col:
            norm_mode = st.toggle(
                "Show percentage share (100% stacked)",
                value=False,
                key="profiles_sev_norm",
            )
            st.altair_chart(
                plot_cluster_severity_distribution(
                    labeled_df,
                    cluster_col="cluster_label",
                    severity_col=severity_col,
                    normalized=norm_mode,
                ),
                alt="Stacked bar chart showing alert severity breakdown across clusters",
            )
        else:
            st.info(
                "No severity column mapped. Map one on Dataset & preprocessing to view severity breakdowns.",
                icon=":material/info:",
            )

with vis_col2:
    with st.container(border=True):
        st.subheader("Cluster feature signature heatmap", icon=":material/insights:")
        if not zscores_df.empty:
            st.altair_chart(
                plot_cluster_feature_heatmap(zscores_df),
                alt="Heatmap of standardized feature z-scores showing distinctive traits per cluster",
            )
            st.caption(
                "Z-scores (`σ`) measure how far each cluster's mean sits above or below the global dataset average."
            )
        else:
            st.info(
                "Include at least one numeric telemetry feature in preprocessing to display the feature heatmap.",
                icon=":material/info:",
            )

# 3. Cluster Drill-down Inspection
with st.container(border=True):
    st.subheader("Inspect alerts within a specific cluster", icon=":material/filter_list:")
    cluster_options = sorted(labeled_df["cluster_label"].unique().tolist())
    selected_cluster = st.selectbox(
        "Choose a cluster to inspect",
        options=cluster_options,
        key="profiles_drilldown_cluster",
    )

    cluster_subset = labeled_df[labeled_df["cluster_label"] == selected_cluster]
    d_cols = st.columns(3)
    d_cols[0].metric(
        "Alerts in cluster",
        f"{len(cluster_subset):,}",
        border=True,
        height="stretch",
    )
    if severity_col and severity_col in cluster_subset.columns:
        hc = int(cluster_subset[severity_col].isin(["High", "Critical"]).sum())
        d_cols[1].metric(
            "High / Critical alerts",
            f"{hc:,}",
            border=True,
            height="stretch",
        )
    else:
        d_cols[1].metric("Algorithm", active.algorithm, border=True, height="stretch")

    if "risk_score" in cluster_subset.columns and cluster_subset["risk_score"].notna().any():
        d_cols[2].metric(
            "Mean risk score",
            f"{cluster_subset['risk_score'].mean():.1f}",
            border=True,
            height="stretch",
        )
    else:
        d_cols[2].metric(
            "Cluster share",
            f"{(len(cluster_subset) / max(len(labeled_df), 1)) * 100:.1f}%",
            border=True,
            height="stretch",
        )

    st.dataframe(
        cluster_subset,
        hide_index=True,
        alt="Detailed security alerts belonging to the selected cluster",
    )

# 4. Downloadable CSV Reports
with st.container(border=True):
    st.subheader("Export labeled reports for SOC review", icon=":material/download:")
    st.caption(
        "Download the full alert dataset enriched with cluster IDs, human-readable cluster labels, "
        "and 2D PCA coordinates, or export the aggregated cluster summary table."
    )
    dl_row = st.container(horizontal=True)
    with dl_row:
        st.download_button(
            "Download labeled alerts CSV",
            data=labeled_df.to_csv(index=False).encode("utf-8"),
            file_name="socassess_labeled_alerts_report.csv",
            mime="text/csv",
            type="primary",
            icon=":material/download:",
            key="btn_download_labeled_csv",
        )
        st.download_button(
            "Download cluster summary CSV",
            data=profiles_df.to_csv(index=False).encode("utf-8"),
            file_name="socassess_cluster_profiles_summary.csv",
            mime="text/csv",
            icon=":material/table_chart:",
            key="btn_download_profiles_csv",
        )
