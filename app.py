"""SOCAssess — Security-Alert Clustering for SOC Review."""

from __future__ import annotations

import streamlit as st

from src.state import init_session_state

st.set_page_config(
    page_title="SOCAssess — Security-Alert Clustering",
    page_icon=":material/shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_session_state()

pages = st.navigation(
    {
        "SOC Operations": [
            st.Page(
                "app_pages/dashboard.py",
                title="Dashboard",
                icon=":material/dashboard:",
                default=True,
                help=(
                    "Security operations overview with alert KPIs, severity breakdown, "
                    "and active clustering status."
                ),
            ),
            st.Page(
                "app_pages/dataset.py",
                title="Dataset & preprocessing",
                icon=":material/database:",
                help=(
                    "Load synthetic demonstration alerts or upload a CSV file, handle "
                    "missing values, encode categories, and scale features."
                ),
            ),
            st.Page(
                "app_pages/clustering.py",
                title="Clustering & PCA",
                icon=":material/hub:",
                help=(
                    "Run K-Means (Elbow & Silhouette), DBSCAN, and Hierarchical "
                    "Agglomerative clustering with 2D PCA visualization."
                ),
            ),
            st.Page(
                "app_pages/profiles.py",
                title="Cluster profiles & reports",
                icon=":material/analytics:",
                help=(
                    "Inspect cluster profiles, alert severity distributions, statistics, "
                    "and download labeled CSV reports."
                ),
            ),
        ],
        "Documentation": [
            st.Page(
                "app_pages/about.py",
                title="Methodology & about",
                icon=":material/info:",
                help=(
                    "Unsupervised ML methodology, algorithm guidance, and academic "
                    "prototype disclaimers."
                ),
            ),
        ],
    },
    position="sidebar",
)

with st.sidebar:
    st.markdown("### :material/shield: SOCAssess")
    st.caption("Security-Alert Clustering for SOC Review")

    raw_df = st.session_state.get("raw_df")
    prep = st.session_state.get("prep_result")
    active = st.session_state.get("active_clustering")

    with st.container(border=True):
        st.markdown("**Session telemetry**")
        if raw_df is not None:
            st.caption(f"Source: {st.session_state.get('dataset_source', 'Unknown')}")
            st.caption(f"Alerts loaded: {len(raw_df):,}")
        if prep is not None:
            st.caption(
                f"Prepared matrix: {prep.X_processed.shape[0]} × {prep.X_processed.shape[1]}"
            )
        else:
            st.caption("Preprocessing: Pending")

        if active is not None:
            sil_txt = (
                f"{active.silhouette:.3f}" if active.silhouette is not None else "N/A"
            )
            st.badge(
                f"{active.algorithm}: {active.n_clusters} clusters (Sil {sil_txt})",
                icon=":material/check_circle:",
                color="blue",
            )
        else:
            st.badge(
                "No active clustering model",
                icon=":material/pending:",
                color="orange",
            )

    st.caption(
        "Academic demonstration prototype using synthetic data. "
        "Not connected to live security systems and not an official NCIIPC application."
    )

st.title(pages.title, icon=pages.icon)
pages.run()
