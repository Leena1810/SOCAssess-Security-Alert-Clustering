"""Unsupervised ML Clustering (K-Means, DBSCAN, Hierarchical) and 2D PCA Workbench."""

from __future__ import annotations

import streamlit as st

from src.clustering import (
    compute_k_distance,
    compute_pca_projection,
    run_agglomerative,
    run_dbscan,
    run_kmeans,
)
from src.state import (
    build_labeled_dataframe,
    cached_kmeans_diagnostics,
    set_active_clustering,
)
from src.visualizations import (
    plot_dendrogram,
    plot_elbow_curve,
    plot_k_distance,
    plot_pca_clusters,
    plot_pca_loadings,
    plot_silhouette_curve,
)

prep = st.session_state.get("prep_result")
if prep is None:
    st.warning(
        "No preprocessed feature matrix is available yet. "
        "Please configure and run preprocessing on the Dataset & preprocessing page first.",
        title="Preprocessing required",
        icon=":material/warning:",
    )
    st.stop()

X = prep.X_processed
n_samples = len(X)
if n_samples < 6:
    st.error(
        "At least 6 preprocessed alert rows are required for clustering.",
        icon=":material/error:",
    )
    st.stop()

st.caption(
    f"Working on {n_samples:,} preprocessed alerts across {X.shape[1]} encoded telemetry dimensions. "
    "Results selected or run here become the active model in Cluster profiles & reports."
)

algo = st.segmented_control(
    "Select clustering algorithm",
    options=["K-Means", "DBSCAN", "Hierarchical"],
    default="K-Means",
    key="clustering_algo_tabs",
)

# ---------------------------------------------------------------------------
# 1. K-Means Clustering
# ---------------------------------------------------------------------------
if algo == "K-Means":
    with st.container(border=True):
        st.subheader("K-Means clustering & Elbow / Silhouette analysis", icon=":material/hub:")
        max_allowed_k = min(12, n_samples - 1)

        ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns(4)
        with ctrl_col1:
            k_max = st.slider(
                "Max k to evaluate",
                min_value=min(4, max_allowed_k),
                max_value=max_allowed_k,
                value=min(10, max_allowed_k),
                key="kmeans_kmax",
            )
        with ctrl_col2:
            selected_k = st.slider(
                "Selected clusters (k)",
                min_value=2,
                max_value=k_max,
                value=min(5, k_max),
                key="kmeans_k",
            )
        with ctrl_col3:
            km_init = st.selectbox(
                "Centroid initialization",
                options=["k-means++", "random"],
                index=0,
                key="kmeans_init",
            )
        with ctrl_col4:
            km_n_init = st.slider(
                "Restarts (n_init)",
                min_value=5,
                max_value=30,
                value=10,
                step=5,
                key="kmeans_n_init",
            )

        X_key = tuple(tuple(float(v) for v in row) for row in X)
        diag_df = cached_kmeans_diagnostics(
            X_key, k_min=2, k_max=int(k_max), init=km_init, n_init=int(km_n_init)
        )

        best_row = diag_df.loc[diag_df["silhouette"].idxmax()]
        best_k = int(best_row["k"])
        best_sil = float(best_row["silhouette"])

        action_row = st.container(horizontal=True, vertical_alignment="center")
        with action_row:
            if st.button(
                f"Apply K-Means (k={selected_k})",
                type="primary",
                icon=":material/check_circle:",
                key="btn_run_kmeans",
            ):
                res = run_kmeans(
                    X,
                    n_clusters=int(selected_k),
                    init=km_init,
                    n_init=int(km_n_init),
                    random_state=42,
                )
                set_active_clustering(res)
                st.toast(f"Active model updated: K-Means (k={selected_k})")

            st.caption(
                f"Highest Silhouette Score across k=2..{k_max}: "
                f"**k={best_k}** ({best_sil:.3f})"
            )

        # Always compute preview for selected_k so charts & metrics stay synchronized
        km_preview = run_kmeans(
            X,
            n_clusters=int(selected_k),
            init=km_init,
            n_init=int(km_n_init),
            random_state=42,
        )
        active_now = st.session_state.get("active_clustering")
        if active_now is None or active_now.algorithm == "K-Means":
            set_active_clustering(km_preview)

        km_metrics = st.columns(4)
        km_metrics[0].metric("Clusters (k)", f"{km_preview.n_clusters}", border=True, height="stretch")
        km_metrics[1].metric(
            "Silhouette score",
            f"{km_preview.silhouette:.3f}" if km_preview.silhouette is not None else "N/A",
            border=True,
            height="stretch",
        )
        km_metrics[2].metric(
            "Inertia (WCSS)",
            f"{km_preview.inertia:,.1f}" if km_preview.inertia is not None else "N/A",
            border=True,
            height="stretch",
        )
        km_metrics[3].metric(
            "Davies-Bouldin index",
            f"{km_preview.davies_bouldin:.3f}" if km_preview.davies_bouldin is not None else "N/A",
            border=True,
            height="stretch",
        )

        diag_c1, diag_c2 = st.columns(2)
        with diag_c1:
            st.markdown("**Elbow method (Inertia vs. k)**")
            st.altair_chart(
                plot_elbow_curve(diag_df, selected_k=int(selected_k)),
                alt="Elbow plot of K-Means inertia across k values with selected k highlighted",
            )
        with diag_c2:
            st.markdown("**Silhouette score vs. k**")
            st.altair_chart(
                plot_silhouette_curve(diag_df, selected_k=int(selected_k)),
                alt="Line chart of K-Means silhouette score across k values with selected k highlighted",
            )

        with st.expander("How K-Means, Elbow, and Silhouette work", icon=":material/info:"):
            st.markdown(
                """
- **K-Means** partitions alerts into *k* spherical groups by minimizing within-cluster sum of squares (**Inertia / WCSS**).
- **Elbow Method**: Look for the bend ("elbow") where adding another cluster yields diminishing reductions in inertia.
- **Silhouette Score** ranges from **-1 to +1** (higher is better): values near `+1` indicate dense, well-separated alert clusters; values near `0` indicate overlapping boundaries.
- **Davies-Bouldin Index**: Lower values indicate tighter, better-separated clusters.
                """
            )

# ---------------------------------------------------------------------------
# 2. DBSCAN Clustering
# ---------------------------------------------------------------------------
elif algo == "DBSCAN":
    with st.container(border=True):
        st.subheader("DBSCAN density-based clustering", icon=":material/radar:")

        d_col1, d_col2, d_col3 = st.columns(3)
        with d_col1:
            eps_val = st.slider(
                "Neighborhood radius (eps)",
                min_value=0.10,
                max_value=6.00,
                value=1.45,
                step=0.05,
                key="dbscan_eps",
            )
        with d_col2:
            min_samples_val = st.slider(
                "Minimum samples (min_samples)",
                min_value=2,
                max_value=min(30, max(3, n_samples // 4)),
                value=min(6, max(2, n_samples // 15)),
                key="dbscan_min_samples",
            )
        with d_col3:
            db_metric = st.selectbox(
                "Distance metric",
                options=["euclidean", "manhattan", "cosine"],
                index=0,
                key="dbscan_metric",
            )

        db_res = run_dbscan(
            X,
            eps=float(eps_val),
            min_samples=int(min_samples_val),
            metric=db_metric,
        )

        if st.button(
            "Set DBSCAN as active model",
            type="primary",
            icon=":material/check_circle:",
            key="btn_apply_dbscan",
        ):
            set_active_clustering(db_res)
            st.toast(
                f"Active model updated: DBSCAN ({db_res.n_clusters} clusters, {db_res.n_noise} noise)"
            )

        active_now = st.session_state.get("active_clustering")
        if active_now is None or active_now.algorithm == "DBSCAN":
            set_active_clustering(db_res)

        db_m = st.columns(4)
        db_m[0].metric("Clusters discovered", f"{db_res.n_clusters}", border=True, height="stretch")
        db_m[1].metric(
            "Noise / Outliers (-1)",
            f"{db_res.n_noise}",
            delta=f"{db_res.noise_pct:.1f}% of alerts",
            delta_color="off",
            border=True,
            height="stretch",
        )
        db_m[2].metric(
            "Silhouette (non-noise)",
            f"{db_res.silhouette:.3f}" if db_res.silhouette is not None else "N/A",
            border=True,
            height="stretch",
        )
        db_m[3].metric(
            "Calinski-Harabasz",
            f"{db_res.calinski_harabasz:,.1f}" if db_res.calinski_harabasz is not None else "N/A",
            border=True,
            height="stretch",
        )

        if db_res.notes:
            st.caption(db_res.notes)

        k_dist_df = compute_k_distance(X, k=int(min_samples_val), metric=db_metric)
        st.markdown("**k-Distance plot for `eps` calibration**")
        st.altair_chart(
            plot_k_distance(k_dist_df, eps=float(eps_val)),
            alt="Sorted k-nearest-neighbor distance curve with horizontal line showing current eps threshold",
        )

        with st.expander("How DBSCAN detects clusters and anomalous outliers", icon=":material/info:"):
            st.markdown(
                """
- **DBSCAN** groups densely packed alerts without requiring a predefined number of clusters.
- **`eps`** defines the neighborhood radius around each alert; **`min_samples`** defines how many neighbors are required to form a dense core region.
- Alerts that do not belong to any dense region are labeled **`-1` (Noise / Outliers)** — valuable in SOC triage for surfacing rare or zero-day anomalies.
- Use the **k-Distance plot** above: the sharp upward bend ("knee") indicates a natural transition between dense alert clusters and sparse outliers.
                """
            )

# ---------------------------------------------------------------------------
# 3. Hierarchical Agglomerative Clustering
# ---------------------------------------------------------------------------
else:
    with st.container(border=True):
        st.subheader("Hierarchical Agglomerative Clustering & dendrogram", icon=":material/account_tree:")

        max_h_clusters = min(12, n_samples - 1)
        h_col1, h_col2, h_col3, h_col4 = st.columns(4)
        with h_col1:
            h_clusters = st.slider(
                "Target clusters",
                min_value=2,
                max_value=max_h_clusters,
                value=min(5, max_h_clusters),
                key="hier_clusters",
            )
        with h_col2:
            h_linkage = st.selectbox(
                "Linkage criterion",
                options=["ward", "complete", "average", "single"],
                index=0,
                key="hier_linkage",
            )
        with h_col3:
            metric_options = ["euclidean"] if h_linkage == "ward" else ["euclidean", "manhattan", "cosine"]
            h_metric = st.selectbox(
                "Distance metric",
                options=metric_options,
                index=0,
                disabled=(h_linkage == "ward"),
                help="Ward linkage requires Euclidean distance.",
                key="hier_metric",
            )
        with h_col4:
            max_leaves = st.slider(
                "Dendrogram leaf cap",
                min_value=15,
                max_value=min(60, n_samples),
                value=min(35, n_samples),
                step=5,
                key="hier_leaves",
            )

        h_res, Z_matrix, cut_height = run_agglomerative(
            X,
            n_clusters=int(h_clusters),
            linkage=h_linkage,
            metric=h_metric,
        )

        if st.button(
            "Set Hierarchical model as active",
            type="primary",
            icon=":material/check_circle:",
            key="btn_apply_hier",
        ):
            set_active_clustering(
                h_res,
                hierarchical_artifacts={
                    "Z": Z_matrix,
                    "cut_height": cut_height,
                    "max_leaves": int(max_leaves),
                },
            )
            st.toast(
                f"Active model updated: Hierarchical ({h_linkage}, {h_clusters} clusters)"
            )

        active_now = st.session_state.get("active_clustering")
        if active_now is None or active_now.algorithm == "Hierarchical Agglomerative":
            set_active_clustering(
                h_res,
                hierarchical_artifacts={
                    "Z": Z_matrix,
                    "cut_height": cut_height,
                    "max_leaves": int(max_leaves),
                },
            )

        h_m = st.columns(4)
        h_m[0].metric("Clusters", f"{h_res.n_clusters}", border=True, height="stretch")
        h_m[1].metric(
            "Linkage / Metric",
            f"{h_linkage} / {h_res.params['metric']}",
            border=True,
            height="stretch",
        )
        h_m[2].metric(
            "Silhouette score",
            f"{h_res.silhouette:.3f}" if h_res.silhouette is not None else "N/A",
            border=True,
            height="stretch",
        )
        h_m[3].metric(
            "Davies-Bouldin index",
            f"{h_res.davies_bouldin:.3f}" if h_res.davies_bouldin is not None else "N/A",
            border=True,
            height="stretch",
        )

        dend_fig = plot_dendrogram(
            Z_matrix,
            n_clusters=int(h_clusters),
            cut_height=cut_height,
            max_leaf_nodes=int(max_leaves),
        )
        st.plotly_chart(
            dend_fig,
            alt="Truncated hierarchical clustering dendrogram showing merge distances and cluster cut threshold",
        )

        with st.expander("How Hierarchical Agglomerative Clustering & dendrograms work", icon=":material/info:"):
            st.markdown(
                """
- **Agglomerative Clustering** starts with each alert as its own cluster and iteratively merges the closest pair until `n_clusters` remain.
- **Ward linkage** minimizes total within-cluster variance (tends to produce compact, balanced alert groups); **Complete / Average / Single** measure pairwise max, mean, or min distances.
- **Dendrogram**: The vertical axis shows linkage distance at each merge; the dashed horizontal line shows where cutting the tree yields the chosen cluster count.
                """
            )

# ---------------------------------------------------------------------------
# 4. Shared 2D PCA Cluster Visualization
# ---------------------------------------------------------------------------
pca_res = st.session_state.get("pca_result")
if pca_res is None:
    pca_res = compute_pca_projection(X, prep.feature_names)
    st.session_state.pca_result = pca_res

active_model = st.session_state.get("active_clustering")

with st.container(border=True):
    st.subheader("2D Principal Component Analysis (PCA) projection", icon=":material/scatter_plot:")
    if active_model is not None:
        labeled_df = build_labeled_dataframe(prep, active_model, pca_res)

        pca_kpis = st.columns(3)
        pca_kpis[0].metric(
            "PC1 explained variance",
            f"{pca_res.explained_variance_ratio[0] * 100:.1f}%",
            border=True,
            height="stretch",
        )
        pca_kpis[1].metric(
            "PC2 explained variance",
            f"{pca_res.explained_variance_ratio[1] * 100:.1f}%",
            border=True,
            height="stretch",
        )
        pca_kpis[2].metric(
            "Cumulative 2D variance",
            f"{pca_res.cumulative_variance * 100:.1f}%",
            border=True,
            height="stretch",
        )

        pca_col_left, pca_col_right = st.columns([3, 2])
        with pca_col_left:
            st.altair_chart(
                plot_pca_clusters(
                    labeled_df,
                    pca_res.explained_variance_ratio,
                    cluster_col="cluster_label",
                ),
                alt="Interactive 2D PCA scatter plot colored by cluster assignments",
            )
        with pca_col_right:
            st.markdown("**Top feature loadings driving PC1 & PC2**")
            st.altair_chart(
                plot_pca_loadings(pca_res.loadings_df, top_n=10),
                alt="Grouped bar chart of top feature loadings on PC1 and PC2",
            )

        st.caption(
            f"Showing {active_model.algorithm} cluster assignments projected from "
            f"{X.shape[1]} preprocessed dimensions onto 2 orthogonal principal components. "
            "Hover over points to inspect individual alert telemetry."
        )
    else:
        st.info(
            "Run one of the clustering algorithms above to overlay cluster assignments on the 2D PCA projection.",
            icon=":material/info:",
        )
