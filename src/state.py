"""Shared session state management and cached helpers for SOCAssess."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.clustering import (
    ClusteringResult,
    PCAResult,
    compute_kmeans_diagnostics,
    compute_pca_projection,
    format_cluster_name,
    run_kmeans,
)
from src.data_generator import ensure_default_dataset
from src.preprocessing import (
    PreprocessingResult,
    detect_column_by_candidates,
    preprocess_data,
    suggest_feature_columns,
)


@st.cache_data(ttl="1h")
def load_bundled_sample_dataset() -> pd.DataFrame:
    """Load and cache the default synthetic SOC security-alert dataset."""
    return ensure_default_dataset()


@st.cache_data(show_spinner=False)
def cached_kmeans_diagnostics(
    X_values: tuple[tuple[float, ...], ...],
    k_min: int,
    k_max: int,
    init: str,
    n_init: int,
) -> pd.DataFrame:
    """Cache K-Means Elbow and Silhouette diagnostics across k values."""
    import numpy as np

    X = np.asarray(X_values, dtype=float)
    return compute_kmeans_diagnostics(
        X, k_min=k_min, k_max=k_max, init=init, n_init=n_init, random_state=42
    )


def apply_dataset(df: pd.DataFrame, source_label: str) -> None:
    """Store a new active dataset in session state and run baseline preprocessing."""
    st.session_state.raw_df = df.copy()
    st.session_state.dataset_source = source_label
    suggested = suggest_feature_columns(df, include_post_hoc_labels=False)
    if not suggested:
        suggested = list(df.columns[: min(5, len(df.columns))])

    st.session_state.prep_config = {
        "selected_features": suggested,
        "numeric_impute": "median",
        "categorical_impute": "most_frequent",
        "encoding": "One-Hot",
        "scaler": "StandardScaler",
    }
    st.session_state.prep_result = None
    st.session_state.pca_result = None
    st.session_state.active_clustering = None
    st.session_state.hierarchical_artifacts = None

    # Automatically prepare default preprocessing + baseline K-Means if feasible
    try:
        prep = preprocess_data(
            df,
            selected_features=suggested,
            numeric_impute_strategy="median",
            categorical_impute_strategy="most_frequent",
            encoding_method="One-Hot",
            scaler_method="StandardScaler",
        )
        st.session_state.prep_result = prep
        st.session_state.pca_result = compute_pca_projection(
            prep.X_processed, prep.feature_names
        )
        if len(prep.X_processed) >= 6:
            default_k = min(5, max(2, len(prep.X_processed) // 10))
            st.session_state.active_clustering = run_kmeans(
                prep.X_processed, n_clusters=default_k
            )
    except Exception:
        # Leave prep_result/clustering unset so the user can configure manually on Dataset page
        pass


def init_session_state() -> None:
    """Initialize global SOCAssess session state once per session."""
    if "raw_df" not in st.session_state:
        default_df = load_bundled_sample_dataset()
        apply_dataset(default_df, "Synthetic demonstration dataset (default)")

    if "severity_col_override" not in st.session_state:
        st.session_state.severity_col_override = None
    if "category_col_override" not in st.session_state:
        st.session_state.category_col_override = None


def set_active_clustering(
    result: ClusteringResult,
    hierarchical_artifacts: dict[str, object] | None = None,
) -> None:
    """Persist the latest clustering result as the active SOC review model."""
    st.session_state.active_clustering = result
    if hierarchical_artifacts is not None:
        st.session_state.hierarchical_artifacts = hierarchical_artifacts


def get_detected_severity_col(df: pd.DataFrame) -> str | None:
    """Resolve the active severity column name if available."""
    override = st.session_state.get("severity_col_override")
    if override and override in df.columns:
        return str(override)
    return detect_column_by_candidates(
        df, ["severity", "alert_severity", "priority", "level"]
    )


def get_detected_category_col(df: pd.DataFrame) -> str | None:
    """Resolve the active alert category column name if available."""
    override = st.session_state.get("category_col_override")
    if override and override in df.columns:
        return str(override)
    return detect_column_by_candidates(
        df, ["alert_category", "category", "attack_type", "signature", "rule_name"]
    )


def build_labeled_dataframe(
    prep: PreprocessingResult,
    clustering: ClusteringResult,
    pca: PCAResult | None,
) -> pd.DataFrame:
    """Combine cleaned alert records with cluster IDs, cluster labels, and PCA coordinates."""
    df_out = prep.cleaned_df.copy()
    df_out["cluster_id"] = clustering.labels
    df_out["cluster_label"] = [format_cluster_name(int(c)) for c in clustering.labels]
    df_out["clustering_algorithm"] = clustering.algorithm
    if pca is not None and len(pca.coords) == len(df_out):
        df_out["PCA_1"] = pca.coords[:, 0].round(4)
        df_out["PCA_2"] = pca.coords[:, 1].round(4)
    return df_out
