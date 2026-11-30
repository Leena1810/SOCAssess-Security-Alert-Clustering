"""Methodology, algorithm reference, and project disclaimers page."""

from __future__ import annotations

import streamlit as st

st.caption(
    "Technical overview of the unsupervised machine learning pipeline powering SOCAssess "
    "and important scope disclaimers."
)

with st.container(border=True):
    st.subheader("Unsupervised ML pipeline architecture", icon=":material/schema:")
    st.mermaid_chart(
        """
flowchart LR
    A["Synthetic / Uploaded Alerts CSV"] --> B["Missing-Value Imputation"]
    B --> C["Categorical Encoding (One-Hot / Ordinal)"]
    C --> D["Feature Scaling (Standard / MinMax / Robust)"]
    D --> E["K-Means (Elbow & Silhouette)"]
    D --> F["DBSCAN (Density & Noise -1)"]
    D --> G["Hierarchical (Ward / Linkage & Dendrogram)"]
    D --> H["2D PCA Projection"]
    E --> I["Cluster Profiles & CSV Export"]
    F --> I
    G --> I
    H --> I
        """,
        alt="Flowchart of the SOCAssess unsupervised machine learning pipeline from CSV ingestion to cluster export",
    )

with st.container(border=True):
    st.subheader("Algorithm comparison for SOC alert triage", icon=":material/biotech:")
    st.table(
        {
            "Algorithm": [
                "K-Means",
                "DBSCAN",
                "Hierarchical Agglomerative",
                "PCA (2D Projection)",
            ],
            "How it works": [
                "Partitions alerts around k centroids by minimizing within-cluster variance (WCSS).",
                "Groups dense regions using radius eps and min_samples; labels sparse points as -1 (Noise).",
                "Builds a bottom-up merge tree (dendrogram) using Ward, Complete, Average, or Single linkage.",
                "Finds orthogonal axes of maximum variance to project high-dimensional telemetry into 2D.",
            ],
            "SOC triage strength": [
                "Fast baseline grouping of known recurring alert campaigns; Elbow & Silhouette guide k.",
                "Discovers arbitrary cluster shapes and isolates rare outlier alerts without preset k.",
                "Reveals nested sub-campaigns and natural merge thresholds via interactive dendrograms.",
                "Visualizes cluster separation and highlights which telemetry features drive variance.",
            ],
        },
        border="horizontal",
    )

with st.container(border=True):
    st.subheader("Scope, safety, and academic disclaimers", icon=":material/security:")
    st.warning(
        "SOCAssess is an academic and educational Unsupervised Machine Learning prototype. "
        "It uses synthetic demonstration data by default, does not connect to any live SIEM, EDR, "
        "firewall, or operational security infrastructure, and is NOT an official NCIIPC application.",
        title="Important prototype notice",
        icon=":material/warning:",
    )
    st.markdown(
        """
- **Synthetic by default**: Built-in alert records use RFC 5737 documentation IP blocks (`192.0.2.0/24`, `198.51.100.0/24`, `203.0.113.0/24`) and RFC 1918 private blocks (`10.x.x.x`).
- **Offline processing**: Uploaded CSV files remain strictly in local session memory (`st.session_state`) and are never transmitted externally.
- **No live integrations**: No network collectors, threat feeds, or active incident-response actions are executed.
        """
    )
