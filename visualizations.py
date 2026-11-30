"""Dark-themed Altair and Plotly visualizations for SOCAssess."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.cluster.hierarchy import dendrogram

CYBER_PALETTE = [
    "#38BDF8",
    "#34D399",
    "#A78BFA",
    "#FB923C",
    "#F87171",
    "#FBBF24",
    "#2DD4BF",
    "#818CF8",
    "#F472B6",
    "#60A5FA",
]

SEVERITY_DOMAIN = ["Critical", "High", "Medium", "Low"]
SEVERITY_COLORS = ["#F87171", "#FB923C", "#FBBF24", "#34D399"]


def _cyber_altair_config(chart: alt.Chart | alt.LayerChart) -> alt.Chart | alt.LayerChart:
    """Apply consistent dark cybersecurity styling to Altair charts."""
    return chart.configure_view(strokeWidth=0).configure_axis(
        gridColor="#1E293B",
        domainColor="#334155",
        tickColor="#334155",
        labelColor="#CBD5E1",
        titleColor="#E2E8F0",
    ).configure_legend(
        labelColor="#CBD5E1",
        titleColor="#E2E8F0",
    ).configure_title(
        color="#F1F5F9",
    )


def plot_severity_distribution(df: pd.DataFrame, severity_col: str) -> alt.Chart:
    """Create a horizontal severity breakdown bar chart."""
    counts = (
        df[severity_col]
        .fillna("Unknown")
        .astype(str)
        .value_counts()
        .rename_axis("severity")
        .reset_index(name="alerts")
    )
    order = [s for s in SEVERITY_DOMAIN if s in counts["severity"].tolist()]
    extra = [s for s in counts["severity"].tolist() if s not in order]
    domain = order + extra

    chart = (
        alt.Chart(counts)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("alerts:Q", title="Alert count"),
            y=alt.Y("severity:N", sort=domain, title=None),
            color=alt.Color(
                "severity:N",
                scale=alt.Scale(
                    domain=SEVERITY_DOMAIN + ["Unknown"],
                    range=SEVERITY_COLORS + ["#94A3B8"],
                ),
                legend=None,
            ),
            tooltip=["severity:N", "alerts:Q"],
        )
        .properties(height=220)
    )
    return _cyber_altair_config(chart)


def plot_category_distribution(df: pd.DataFrame, category_col: str) -> alt.Chart:
    """Create an alert category breakdown bar chart."""
    counts = (
        df[category_col]
        .fillna("Unknown")
        .astype(str)
        .value_counts()
        .rename_axis("category")
        .reset_index(name="alerts")
    )
    chart = (
        alt.Chart(counts)
        .mark_bar(cornerRadiusEnd=4, color="#38BDF8")
        .encode(
            x=alt.X("alerts:Q", title="Alert count"),
            y=alt.Y("category:N", sort="-x", title=None),
            tooltip=["category:N", "alerts:Q"],
        )
        .properties(height=220)
    )
    return _cyber_altair_config(chart)


def plot_missing_values(schema_df: pd.DataFrame) -> alt.Chart:
    """Visualize missing-value counts per column."""
    missing = schema_df[schema_df["missing_count"] > 0].copy()
    if missing.empty:
        missing = pd.DataFrame(
            {"column": ["No missing values"], "missing_count": [0], "missing_pct": [0.0]}
        )

    chart = (
        alt.Chart(missing)
        .mark_bar(cornerRadiusEnd=4, color="#FB923C")
        .encode(
            x=alt.X("missing_count:Q", title="Missing entries"),
            y=alt.Y("column:N", sort="-x", title=None),
            tooltip=["column:N", "missing_count:Q", "missing_pct:Q"],
        )
        .properties(height=max(160, min(320, 34 * len(missing))))
    )
    return _cyber_altair_config(chart)


def plot_elbow_curve(diag_df: pd.DataFrame, selected_k: int) -> alt.LayerChart:
    """Plot K-Means inertia (WCSS) across k with a highlight marker on selected_k."""
    base = alt.Chart(diag_df).encode(
        x=alt.X("k:O", title="Number of clusters (k)"),
        y=alt.Y("inertia:Q", title="Inertia (WCSS)"),
        tooltip=[
            alt.Tooltip("k:O", title="k"),
            alt.Tooltip("inertia:Q", title="Inertia", format=",.1f"),
            alt.Tooltip("silhouette:Q", title="Silhouette", format=".3f"),
        ],
    )
    line = base.mark_line(color="#38BDF8", strokeWidth=2.5)
    points = base.mark_circle(size=70, color="#38BDF8")
    selected = (
        alt.Chart(diag_df[diag_df["k"] == selected_k])
        .mark_point(size=180, filled=True, color="#FBBF24", stroke="#0B1120", strokeWidth=2)
        .encode(x="k:O", y="inertia:Q")
    )
    return _cyber_altair_config((line + points + selected).properties(height=270))


def plot_silhouette_curve(diag_df: pd.DataFrame, selected_k: int) -> alt.LayerChart:
    """Plot K-Means Silhouette Score across k with a highlight marker on selected_k."""
    valid = diag_df.dropna(subset=["silhouette"])
    base = alt.Chart(valid).encode(
        x=alt.X("k:O", title="Number of clusters (k)"),
        y=alt.Y("silhouette:Q", title="Silhouette score", scale=alt.Scale(zero=False)),
        tooltip=[
            alt.Tooltip("k:O", title="k"),
            alt.Tooltip("silhouette:Q", title="Silhouette", format=".4f"),
            alt.Tooltip("davies_bouldin:Q", title="Davies-Bouldin", format=".3f"),
        ],
    )
    line = base.mark_line(color="#34D399", strokeWidth=2.5)
    points = base.mark_circle(size=70, color="#34D399")
    selected = (
        alt.Chart(valid[valid["k"] == selected_k])
        .mark_point(size=180, filled=True, color="#FBBF24", stroke="#0B1120", strokeWidth=2)
        .encode(x="k:O", y="silhouette:Q")
    )
    return _cyber_altair_config((line + points + selected).properties(height=270))


def plot_k_distance(k_dist_df: pd.DataFrame, eps: float) -> alt.LayerChart:
    """Plot sorted k-distance curve alongside the active DBSCAN eps threshold."""
    line = (
        alt.Chart(k_dist_df)
        .mark_line(color="#38BDF8", strokeWidth=2.2)
        .encode(
            x=alt.X("sorted_index:Q", title="Sorted alert index"),
            y=alt.Y("k_distance:Q", title="k-nearest-neighbor distance"),
            tooltip=[
                alt.Tooltip("sorted_index:Q", title="Index"),
                alt.Tooltip("k_distance:Q", title="Distance", format=".3f"),
            ],
        )
    )
    rule_df = pd.DataFrame({"eps": [eps]})
    rule = (
        alt.Chart(rule_df)
        .mark_rule(color="#F87171", strokeDash=[6, 4], strokeWidth=2)
        .encode(y="eps:Q")
    )
    return _cyber_altair_config((line + rule).properties(height=260))


def plot_dendrogram(
    Z: np.ndarray,
    n_clusters: int,
    cut_height: float | None = None,
    max_leaf_nodes: int = 35,
) -> go.Figure:
    """Render an interactive dark-themed dendrogram using scipy coordinates and Plotly."""
    dend = dendrogram(
        Z,
        truncate_mode="lastp",
        p=max_leaf_nodes,
        no_plot=True,
        color_threshold=cut_height if cut_height is not None else 0,
    )

    fig = go.Figure()
    color_map: dict[str, str] = {}
    palette_idx = 0

    for xs, ys, c in zip(dend["icoord"], dend["dcoord"], dend["color_list"]):
        if c not in color_map:
            if c in ("C0", "b"):
                color_map[c] = "#64748B"
            else:
                color_map[c] = CYBER_PALETTE[palette_idx % len(CYBER_PALETTE)]
                palette_idx += 1

        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line=dict(color=color_map[c], width=2),
                hoverinfo="y",
                showlegend=False,
            )
        )

    if cut_height is not None:
        fig.add_hline(
            y=cut_height,
            line_dash="dash",
            line_color="#FBBF24",
            line_width=1.8,
            annotation_text=f"Cut threshold ({n_clusters} clusters)",
            annotation_position="top left",
            annotation_font_color="#FBBF24",
        )

    tick_vals = [5 + 10 * i for i in range(len(dend["ivl"]))]
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.5)",
        font=dict(color="#CBD5E1", family="Inter, sans-serif", size=12),
        height=390,
        margin=dict(l=45, r=20, t=28, b=55),
        xaxis=dict(
            title="Alert leaf / merged cluster size",
            tickmode="array",
            tickvals=tick_vals,
            ticktext=dend["ivl"],
            tickangle=-45,
            showgrid=False,
            zeroline=False,
            linecolor="#334155",
        ),
        yaxis=dict(
            title="Linkage distance",
            gridcolor="#1E293B",
            zeroline=False,
            linecolor="#334155",
        ),
    )
    return fig


def plot_pca_clusters(
    pca_df: pd.DataFrame,
    variance_ratio: tuple[float, float],
    cluster_col: str = "Cluster",
) -> alt.Chart:
    """Render a 2D PCA cluster scatter plot with SOC alert hover tooltips."""
    unique_clusters = sorted(pca_df[cluster_col].astype(str).unique())
    non_noise = [c for c in unique_clusters if "Noise" not in c]
    noise = [c for c in unique_clusters if "Noise" in c]
    domain = non_noise + noise
    range_colors = [CYBER_PALETTE[i % len(CYBER_PALETTE)] for i in range(len(non_noise))]
    if noise:
        range_colors.append("#94A3B8")

    tooltip_fields = [
        alt.Tooltip("PC1:Q", format=".2f"),
        alt.Tooltip("PC2:Q", format=".2f"),
        alt.Tooltip(f"{cluster_col}:N", title="Cluster"),
    ]
    for candidate, title in [
        ("alert_id", "Alert ID"),
        ("severity", "Severity"),
        ("alert_category", "Category"),
        ("protocol", "Protocol"),
        ("risk_score", "Risk score"),
        ("bytes_transferred", "Bytes"),
    ]:
        if candidate in pca_df.columns:
            tooltip_fields.append(alt.Tooltip(f"{candidate}:N", title=title))

    chart = (
        alt.Chart(pca_df)
        .mark_circle(size=78, opacity=0.88, stroke="#0B1120", strokeWidth=0.6)
        .encode(
            x=alt.X(
                "PC1:Q",
                title=f"PC1 ({variance_ratio[0] * 100:.1f}% variance)",
            ),
            y=alt.Y(
                "PC2:Q",
                title=f"PC2 ({variance_ratio[1] * 100:.1f}% variance)",
            ),
            color=alt.Color(
                f"{cluster_col}:N",
                title="Cluster",
                scale=alt.Scale(domain=domain, range=range_colors),
            ),
            tooltip=tooltip_fields,
        )
        .properties(height=390)
        .interactive()
    )
    return _cyber_altair_config(chart)


def plot_pca_loadings(loadings_df: pd.DataFrame, top_n: int = 10) -> alt.Chart:
    """Plot top feature contributions to PC1 and PC2."""
    top = loadings_df.head(top_n).melt(
        id_vars="feature",
        value_vars=["PC1_loading", "PC2_loading"],
        var_name="component",
        value_name="loading",
    )
    top["component"] = top["component"].replace(
        {"PC1_loading": "PC1", "PC2_loading": "PC2"}
    )
    chart = (
        alt.Chart(top)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            x=alt.X("loading:Q", title="PCA component loading"),
            y=alt.Y("feature:N", sort=top["feature"].tolist(), title=None),
            color=alt.Color(
                "component:N",
                title="Component",
                scale=alt.Scale(domain=["PC1", "PC2"], range=["#38BDF8", "#A78BFA"]),
            ),
            yOffset="component:N",
            tooltip=["feature:N", "component:N", alt.Tooltip("loading:Q", format=".3f")],
        )
        .properties(height=max(220, min(360, 28 * len(loadings_df.head(top_n)))))
    )
    return _cyber_altair_config(chart)


def plot_cluster_severity_distribution(
    df_labeled: pd.DataFrame,
    cluster_col: str,
    severity_col: str,
    normalized: bool = False,
) -> alt.Chart:
    """Plot alert severity breakdown across discovered clusters."""
    grouped = (
        df_labeled.assign(
            _cluster=df_labeled[cluster_col].astype(str),
            _severity=df_labeled[severity_col].fillna("Unknown").astype(str),
        )
        .groupby(["_cluster", "_severity"], as_index=False)
        .size()
        .rename(columns={"size": "alerts"})
    )

    present_sevs = grouped["_severity"].unique().tolist()
    ordered = [s for s in SEVERITY_DOMAIN if s in present_sevs] + [
        s for s in present_sevs if s not in SEVERITY_DOMAIN
    ]

    x_enc = alt.X(
        "alerts:Q",
        title="Share of cluster alerts" if normalized else "Alert count",
        stack="normalize" if normalized else "zero",
    )

    chart = (
        alt.Chart(grouped)
        .mark_bar(cornerRadiusEnd=2)
        .encode(
            x=x_enc,
            y=alt.Y("_cluster:N", title="Cluster"),
            color=alt.Color(
                "_severity:N",
                title="Severity",
                scale=alt.Scale(
                    domain=ordered,
                    range=[
                        SEVERITY_COLORS[SEVERITY_DOMAIN.index(s)]
                        if s in SEVERITY_DOMAIN
                        else "#94A3B8"
                        for s in ordered
                    ],
                ),
            ),
            tooltip=[
                alt.Tooltip("_cluster:N", title="Cluster"),
                alt.Tooltip("_severity:N", title="Severity"),
                alt.Tooltip("alerts:Q", title="Alerts"),
            ],
        )
        .properties(height=max(220, min(420, 42 * grouped["_cluster"].nunique())))
    )
    return _cyber_altair_config(chart)


def plot_cluster_feature_heatmap(zscores_df: pd.DataFrame) -> alt.Chart:
    """Render a standardized z-score heatmap comparing numeric feature centroids per cluster."""
    chart = (
        alt.Chart(zscores_df)
        .mark_rect(cornerRadius=3)
        .encode(
            x=alt.X("feature:N", title="Telemetry feature"),
            y=alt.Y("cluster:N", title="Cluster"),
            color=alt.Color(
                "z_score:Q",
                title="Z-score (σ)",
                scale=alt.Scale(scheme="redblue", domainMid=0, reverse=True),
            ),
            tooltip=[
                alt.Tooltip("cluster:N", title="Cluster"),
                alt.Tooltip("feature:N", title="Feature"),
                alt.Tooltip("z_score:Q", title="Z-score", format="+.2f"),
                alt.Tooltip("mean_value:Q", title="Cluster mean", format=",.2f"),
            ],
        )
        .properties(height=max(220, min(420, 44 * zscores_df["cluster"].nunique())))
    )
    return _cyber_altair_config(chart)
