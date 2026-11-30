"""Unsupervised ML algorithms, PCA projection, and cluster profiling for SOCAssess."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage as scipy_linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors


@dataclass(frozen=True)
class ClusteringResult:
    """Standardized output across K-Means, DBSCAN, and Hierarchical clustering."""

    algorithm: str
    labels: np.ndarray
    n_clusters: int
    n_noise: int
    noise_pct: float
    silhouette: float | None
    calinski_harabasz: float | None
    davies_bouldin: float | None
    inertia: float | None
    params: dict[str, Any]
    notes: str = ""


@dataclass(frozen=True)
class PCAResult:
    """Two-dimensional PCA projection and feature loadings."""

    coords: np.ndarray
    explained_variance_ratio: tuple[float, float]
    cumulative_variance: float
    loadings_df: pd.DataFrame


def _compute_internal_metrics(
    X: np.ndarray,
    labels: np.ndarray,
    exclude_noise: bool = True,
) -> tuple[float | None, float | None, float | None, str]:
    """Safely compute Silhouette, Calinski-Harabasz, and Davies-Bouldin indices."""
    if exclude_noise:
        mask = labels != -1
        X_eval = X[mask]
        labels_eval = labels[mask]
    else:
        X_eval = X
        labels_eval = labels

    unique_labels = np.unique(labels_eval)
    n_eval = len(labels_eval)
    if len(unique_labels) < 2:
        return None, None, None, "Requires at least 2 distinct clusters to compute validity metrics."
    if n_eval <= len(unique_labels):
        return None, None, None, "Too few non-noise samples relative to cluster count."

    sil = float(silhouette_score(X_eval, labels_eval))
    ch = float(calinski_harabasz_score(X_eval, labels_eval))
    db = float(davies_bouldin_score(X_eval, labels_eval))
    return sil, ch, db, ""


def compute_kmeans_diagnostics(
    X: np.ndarray,
    k_min: int = 2,
    k_max: int = 10,
    init: str = "k-means++",
    n_init: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Evaluate K-Means inertia (Elbow WCSS) and validity metrics across k values."""
    n_samples = len(X)
    safe_k_min = max(2, min(k_min, n_samples - 1))
    safe_k_max = max(safe_k_min, min(k_max, n_samples - 1))

    rows: list[dict[str, Any]] = []
    for k in range(safe_k_min, safe_k_max + 1):
        model = KMeans(
            n_clusters=k,
            init=init,
            n_init=n_init,
            random_state=random_state,
        )
        labels = model.fit_predict(X)
        sil, ch, db, _ = _compute_internal_metrics(X, labels, exclude_noise=False)
        rows.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette": sil,
                "calinski_harabasz": ch,
                "davies_bouldin": db,
            }
        )
    return pd.DataFrame(rows)


def run_kmeans(
    X: np.ndarray,
    n_clusters: int = 5,
    init: str = "k-means++",
    n_init: int = 10,
    random_state: int = 42,
) -> ClusteringResult:
    """Fit K-Means clustering on preprocessed telemetry features."""
    safe_k = max(2, min(n_clusters, len(X) - 1))
    model = KMeans(
        n_clusters=safe_k,
        init=init,
        n_init=n_init,
        random_state=random_state,
    )
    labels = model.fit_predict(X)
    sil, ch, db, notes = _compute_internal_metrics(X, labels, exclude_noise=False)

    return ClusteringResult(
        algorithm="K-Means",
        labels=labels,
        n_clusters=int(len(np.unique(labels))),
        n_noise=0,
        noise_pct=0.0,
        silhouette=sil,
        calinski_harabasz=ch,
        davies_bouldin=db,
        inertia=float(model.inertia_),
        params={
            "n_clusters": safe_k,
            "init": init,
            "n_init": n_init,
            "random_state": random_state,
        },
        notes=notes,
    )


def compute_k_distance(
    X: np.ndarray,
    k: int = 5,
    metric: str = "euclidean",
) -> pd.DataFrame:
    """Compute sorted k-nearest-neighbor distances to guide DBSCAN eps selection."""
    n_neighbors = max(2, min(k, len(X)))
    nn = NearestNeighbors(n_neighbors=n_neighbors, metric=metric)
    nn.fit(X)
    distances, _ = nn.kneighbors(X)
    k_distances = np.sort(distances[:, -1])
    return pd.DataFrame(
        {
            "sorted_index": np.arange(1, len(k_distances) + 1),
            "k_distance": k_distances,
        }
    )


def run_dbscan(
    X: np.ndarray,
    eps: float = 1.5,
    min_samples: int = 5,
    metric: str = "euclidean",
) -> ClusteringResult:
    """Fit DBSCAN density-based clustering with adjustable neighborhood parameters."""
    model = DBSCAN(eps=eps, min_samples=min_samples, metric=metric)
    labels = model.fit_predict(X)

    n_noise = int((labels == -1).sum())
    noise_pct = round((n_noise / max(len(labels), 1)) * 100.0, 2)
    unique_clusters = [c for c in np.unique(labels) if c != -1]
    sil, ch, db, notes = _compute_internal_metrics(X, labels, exclude_noise=True)
    if sil is not None and n_noise > 0:
        notes = (
            f"Validity scores computed over {len(labels) - n_noise} clustered alerts "
            f"(excluding {n_noise} noise outliers)."
        )

    return ClusteringResult(
        algorithm="DBSCAN",
        labels=labels,
        n_clusters=len(unique_clusters),
        n_noise=n_noise,
        noise_pct=noise_pct,
        silhouette=sil,
        calinski_harabasz=ch,
        davies_bouldin=db,
        inertia=None,
        params={
            "eps": eps,
            "min_samples": min_samples,
            "metric": metric,
        },
        notes=notes,
    )


def compute_linkage_matrix(
    X: np.ndarray,
    method: str = "ward",
    metric: str = "euclidean",
) -> tuple[np.ndarray, str]:
    """Compute hierarchical linkage matrix, enforcing euclidean for Ward linkage."""
    effective_metric = "euclidean" if method == "ward" else metric
    Z = scipy_linkage(X, method=method, metric=effective_metric)
    return Z, effective_metric


def compute_dendrogram_cut_height(Z: np.ndarray, n_clusters: int) -> float | None:
    """Estimate the merge height corresponding to cutting the dendrogram into n_clusters."""
    n_samples = len(Z) + 1
    if n_clusters < 2 or n_clusters >= n_samples or len(Z) < 2:
        return None
    upper = float(Z[-(n_clusters - 1), 2])
    lower = float(Z[-n_clusters, 2])
    return (upper + lower) / 2.0


def run_agglomerative(
    X: np.ndarray,
    n_clusters: int = 5,
    linkage: str = "ward",
    metric: str = "euclidean",
) -> tuple[ClusteringResult, np.ndarray, float | None]:
    """Fit Hierarchical Agglomerative Clustering and return linkage matrix for dendrogram."""
    safe_k = max(2, min(n_clusters, len(X) - 1))
    effective_metric = "euclidean" if linkage == "ward" else metric

    model = AgglomerativeClustering(
        n_clusters=safe_k,
        linkage=linkage,
        metric=effective_metric,
    )
    labels = model.fit_predict(X)
    sil, ch, db, notes = _compute_internal_metrics(X, labels, exclude_noise=False)

    Z, _ = compute_linkage_matrix(X, method=linkage, metric=effective_metric)
    cut_height = compute_dendrogram_cut_height(Z, safe_k)

    result = ClusteringResult(
        algorithm="Hierarchical Agglomerative",
        labels=labels,
        n_clusters=int(len(np.unique(labels))),
        n_noise=0,
        noise_pct=0.0,
        silhouette=sil,
        calinski_harabasz=ch,
        davies_bouldin=db,
        inertia=None,
        params={
            "n_clusters": safe_k,
            "linkage": linkage,
            "metric": effective_metric,
        },
        notes=notes,
    )
    return result, Z, cut_height


def compute_pca_projection(
    X: np.ndarray,
    feature_names: list[str],
) -> PCAResult:
    """Project high-dimensional preprocessed features onto 2 principal components."""
    n_features = X.shape[1]
    if n_features == 1:
        coords = np.column_stack([X[:, 0], np.zeros(len(X))])
        loadings_df = pd.DataFrame(
            {
                "feature": feature_names,
                "PC1_loading": [1.0],
                "PC2_loading": [0.0],
                "abs_importance": [1.0],
            }
        )
        return PCAResult(
            coords=coords,
            explained_variance_ratio=(1.0, 0.0),
            cumulative_variance=1.0,
            loadings_df=loadings_df,
        )

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    ratios = (
        float(pca.explained_variance_ratio_[0]),
        float(pca.explained_variance_ratio_[1]),
    )
    loadings = pd.DataFrame(
        {
            "feature": feature_names,
            "PC1_loading": pca.components_[0],
            "PC2_loading": pca.components_[1],
        }
    )
    loadings["abs_importance"] = (
        loadings["PC1_loading"].abs() + loadings["PC2_loading"].abs()
    )
    loadings = loadings.sort_values("abs_importance", ascending=False).reset_index(
        drop=True
    )

    return PCAResult(
        coords=coords,
        explained_variance_ratio=ratios,
        cumulative_variance=float(sum(ratios)),
        loadings_df=loadings,
    )


def format_cluster_name(label: int) -> str:
    """Convert integer cluster label to a readable SOC display name."""
    if int(label) == -1:
        return "Noise / Outliers (-1)"
    return f"Cluster {int(label)}"


def build_cluster_profiles(
    df_labeled: pd.DataFrame,
    cluster_id_col: str,
    numeric_cols: list[str],
    severity_col: str | None = None,
    category_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize cluster sizes, feature centroids, dominant traits, and z-score profiles."""
    working = df_labeled.copy()
    available_num = [
        c for c in numeric_cols if c in working.columns and pd.api.types.is_numeric_dtype(working[c])
    ]

    # Global mean and std for z-score signature identification
    global_means = working[available_num].mean() if available_num else pd.Series(dtype=float)
    global_stds = (
        working[available_num].std().replace(0, np.nan)
        if available_num
        else pd.Series(dtype=float)
    )

    total_alerts = max(len(working), 1)
    profile_rows: list[dict[str, Any]] = []
    zscore_rows: list[dict[str, Any]] = []

    unique_ids = sorted(working[cluster_id_col].unique())
    for cid in unique_ids:
        sub = working[working[cluster_id_col] == cid]
        cname = format_cluster_name(int(cid))
        count = len(sub)
        share_pct = round((count / total_alerts) * 100.0, 1)

        row: dict[str, Any] = {
            "cluster_id": int(cid),
            "cluster": cname,
            "alert_count": count,
            "share_pct": share_pct,
        }

        if severity_col and severity_col in sub.columns:
            sev_series = sub[severity_col].dropna().astype(str)
            high_crit = int(sev_series.isin(["High", "Critical"]).sum())
            row["high_critical_pct"] = round((high_crit / max(count, 1)) * 100.0, 1)
            row["top_severity"] = (
                str(sev_series.mode().iloc[0]) if not sev_series.empty else "Unknown"
            )

        if category_col and category_col in sub.columns:
            cat_series = sub[category_col].dropna().astype(str)
            row["dominant_category"] = (
                str(cat_series.mode().iloc[0]) if not cat_series.empty else "Unknown"
            )

        # Numeric means & z-scores
        z_pairs: list[tuple[str, float]] = []
        for col in available_num:
            col_mean = float(sub[col].mean()) if sub[col].notna().any() else 0.0
            row[f"avg_{col}"] = round(col_mean, 2)
            std_val = global_stds.get(col, np.nan)
            if pd.notna(std_val) and std_val > 0:
                z_val = (col_mean - float(global_means[col])) / float(std_val)
            else:
                z_val = 0.0
            z_pairs.append((col, z_val))
            zscore_rows.append(
                {
                    "cluster": cname,
                    "feature": col,
                    "z_score": round(float(z_val), 3),
                    "mean_value": round(col_mean, 2),
                }
            )

        if int(cid) == -1:
            row["triage_signature"] = "Isolated anomalous telemetry (outlier candidate)"
        elif z_pairs:
            top_pos = sorted(z_pairs, key=lambda x: abs(x[1]), reverse=True)[:2]
            traits = [
                f"{'Elevated' if zv >= 0 else 'Low'} {feat} ({zv:+.1f}σ)"
                for feat, zv in top_pos
            ]
            row["triage_signature"] = "; ".join(traits)
        else:
            row["triage_signature"] = "Categorical behavioral grouping"

        profile_rows.append(row)

    profiles_df = pd.DataFrame(profile_rows)
    zscores_df = pd.DataFrame(zscore_rows)
    return profiles_df, zscores_df
