"""Dataset upload, synthetic generation, schema inspection, and preprocessing page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.data_generator import generate_synthetic_alerts
from src.preprocessing import (
    inspect_dataset,
    preprocess_data,
    suggest_feature_columns,
)
from src.state import (
    apply_dataset,
    get_detected_category_col,
    get_detected_severity_col,
    load_bundled_sample_dataset,
)
from src.clustering import compute_pca_projection
from src.visualizations import plot_missing_values

st.caption(
    "Upload a custom CSV security-alert dataset or generate synthetic demonstration alerts, "
    "then configure missing-value imputation, categorical encoding, and feature scaling."
)

# Section 1: Data Source Selection
src_col1, src_col2 = st.columns(2)

with src_col1:
    with st.container(border=True):
        st.subheader("Synthetic demonstration dataset", icon=":material/science:")
        st.caption(
            "Generate realistic synthetic SOC alerts across 5 attack archetypes "
            "with controlled missing values and rare outliers."
        )
        syn_rows = st.slider(
            "Number of synthetic alerts",
            min_value=100,
            max_value=1000,
            value=300,
            step=50,
            key="syn_rows_slider",
        )
        syn_col_a, syn_col_b = st.columns(2)
        with syn_col_a:
            syn_seed = st.number_input(
                "Random seed",
                min_value=1,
                max_value=9999,
                value=42,
                step=1,
                key="syn_seed_input",
            )
        with syn_col_b:
            syn_missing = st.slider(
                "Missing value rate (%)",
                min_value=0,
                max_value=15,
                value=3,
                step=1,
                key="syn_missing_slider",
            )

        btn_row = st.container(horizontal=True)
        with btn_row:
            if st.button(
                "Generate synthetic alerts",
                type="primary",
                icon=":material/auto_awesome:",
                key="btn_generate_synthetic",
            ):
                df_gen = generate_synthetic_alerts(
                    n_alerts=int(syn_rows),
                    seed=int(syn_seed),
                    missing_rate=float(syn_missing) / 100.0,
                )
                apply_dataset(
                    df_gen,
                    f"Synthetic generated ({int(syn_rows)} alerts, seed={int(syn_seed)})",
                )
                st.toast("Generated synthetic security-alert dataset.")
                st.rerun()

            if st.button(
                "Reset to bundled sample",
                icon=":material/restart_alt:",
                key="btn_reset_sample",
            ):
                df_default = load_bundled_sample_dataset()
                apply_dataset(df_default, "Synthetic demonstration dataset (default)")
                st.session_state.pop("last_uploaded_file_sig", None)
                st.toast("Restored bundled 300-alert synthetic sample.")
                st.rerun()

with src_col2:
    with st.container(border=True):
        st.subheader("Upload custom CSV dataset", icon=":material/upload:")
        st.caption(
            "Upload any tabular security-alert CSV file. Numeric and low-cardinality "
            "categorical columns are auto-detected for preprocessing."
        )
        uploaded_file = st.file_uploader(
            "Select a CSV file",
            type=["csv"],
            key="csv_file_uploader",
            help="Maximum recommended size for interactive clustering: 20,000 rows.",
        )

        if uploaded_file is not None:
            file_sig = f"{uploaded_file.name}:{uploaded_file.size}"
            if st.session_state.get("last_uploaded_file_sig") != file_sig:
                try:
                    uploaded_df = pd.read_csv(uploaded_file)
                    if uploaded_df.empty or len(uploaded_df.columns) < 2:
                        st.error(
                            "The uploaded CSV must contain at least 2 columns and 1 row.",
                            icon=":material/error:",
                        )
                    elif len(uploaded_df) < 10:
                        st.error(
                            "Upload at least 10 alert rows for unsupervised clustering.",
                            icon=":material/error:",
                        )
                    else:
                        st.session_state.last_uploaded_file_sig = file_sig
                        apply_dataset(uploaded_df, f"Uploaded CSV ({uploaded_file.name})")
                        st.toast(f"Loaded {uploaded_file.name} ({len(uploaded_df):,} rows).")
                        st.rerun()
                except Exception as exc:
                    st.error(
                        f"Could not parse CSV file: {exc}",
                        icon=":material/error:",
                    )

        raw_df_download = st.session_state.raw_df
        st.download_button(
            "Download current raw dataset (CSV)",
            data=raw_df_download.to_csv(index=False).encode("utf-8"),
            file_name="socassess_raw_alerts.csv",
            mime="text/csv",
            icon=":material/download:",
            key="btn_download_raw_csv",
        )

raw_df = st.session_state.raw_df
schema_df = inspect_dataset(raw_df)

# Section 2: Dataset Overview & Schema Inspection
with st.container(border=True):
    st.subheader("Dataset overview & missing-value profile", icon=":material/table_chart:")
    m_cols = st.columns(4)
    m_cols[0].metric("Rows", f"{len(raw_df):,}", border=True, height="stretch")
    m_cols[1].metric("Columns", f"{len(raw_df.columns)}", border=True, height="stretch")
    m_cols[2].metric(
        "Missing cells",
        f"{int(raw_df.isna().sum().sum()):,}",
        border=True,
        height="stretch",
    )
    m_cols[3].metric(
        "Duplicate rows",
        f"{int(raw_df.duplicated().sum()):,}",
        border=True,
        height="stretch",
    )

    view_mode = st.segmented_control(
        "Inspection view",
        ["Data preview", "Schema & missing values"],
        default="Data preview",
        key="dataset_view_mode",
    )
    if view_mode == "Data preview":
        st.dataframe(
            raw_df.head(50),
            hide_index=True,
            alt="Preview of the first 50 rows of the loaded security-alert dataset",
        )
    else:
        s_col1, s_col2 = st.columns([3, 2])
        with s_col1:
            st.dataframe(
                schema_df,
                hide_index=True,
                column_config={
                    "missing_pct": st.column_config.NumberColumn(
                        "Missing %", format="%.2f%%"
                    )
                },
                alt="Column schema showing data types, missing value counts, and unique counts",
            )
        with s_col2:
            st.altair_chart(
                plot_missing_values(schema_df),
                alt="Bar chart of missing value counts by column",
            )

# Section 3: Preprocessing Pipeline Configuration
with st.container(border=True):
    st.subheader("Preprocessing & feature engineering pipeline", icon=":material/tune:")
    st.caption(
        "Select behavioral features for unsupervised learning and configure how missing values, "
        "categorical variables, and differing numeric scales are transformed."
    )

    cfg = st.session_state.prep_config
    all_columns = list(raw_df.columns)
    default_selected = [c for c in cfg["selected_features"] if c in all_columns]
    if not default_selected:
        default_selected = suggest_feature_columns(raw_df)

    with st.form("preprocessing_form"):
        selected_features = st.multiselect(
            "Features used for clustering",
            options=all_columns,
            default=default_selected,
            help=(
                "Identifiers (alert_id, timestamp, source_ip) and ground-truth labels "
                "(alert_category) are excluded by default so clustering discovers structure "
                "purely from behavioral telemetry."
            ),
        )

        p_col1, p_col2, p_col3, p_col4 = st.columns(4)
        with p_col1:
            numeric_impute = st.selectbox(
                "Numeric missing values",
                options=["median", "mean", "most_frequent", "drop_rows"],
                index=["median", "mean", "most_frequent", "drop_rows"].index(
                    cfg.get("numeric_impute", "median")
                ),
            )
        with p_col2:
            categorical_impute = st.selectbox(
                "Categorical missing values",
                options=["most_frequent", "constant", "drop_rows"],
                index=["most_frequent", "constant", "drop_rows"].index(
                    cfg.get("categorical_impute", "most_frequent")
                ),
            )
        with p_col3:
            encoding_method = st.selectbox(
                "Categorical encoding",
                options=["One-Hot", "Ordinal"],
                index=["One-Hot", "Ordinal"].index(cfg.get("encoding", "One-Hot")),
            )
        with p_col4:
            scaler_method = st.selectbox(
                "Feature scaling",
                options=["StandardScaler", "MinMaxScaler", "RobustScaler", "None"],
                index=["StandardScaler", "MinMaxScaler", "RobustScaler", "None"].index(
                    cfg.get("scaler", "StandardScaler")
                ),
            )

        map_col1, map_col2 = st.columns(2)
        detected_sev = get_detected_severity_col(raw_df)
        detected_cat = get_detected_category_col(raw_df)
        sev_options = ["(None)"] + all_columns
        cat_options = ["(None)"] + all_columns

        with map_col1:
            sev_choice = st.selectbox(
                "Severity column (for SOC reporting)",
                options=sev_options,
                index=sev_options.index(detected_sev) if detected_sev in sev_options else 0,
            )
        with map_col2:
            cat_choice = st.selectbox(
                "Alert category column (for post-hoc review)",
                options=cat_options,
                index=cat_options.index(detected_cat) if detected_cat in cat_options else 0,
            )

        submitted = st.form_submit_button(
            "Run preprocessing pipeline",
            type="primary",
            icon=":material/check_circle:",
        )

    if submitted:
        st.session_state.severity_col_override = None if sev_choice == "(None)" else sev_choice
        st.session_state.category_col_override = None if cat_choice == "(None)" else cat_choice
        st.session_state.prep_config = {
            "selected_features": selected_features,
            "numeric_impute": numeric_impute,
            "categorical_impute": categorical_impute,
            "encoding": encoding_method,
            "scaler": scaler_method,
        }
        try:
            prep_res = preprocess_data(
                raw_df,
                selected_features=selected_features,
                numeric_impute_strategy=numeric_impute,
                categorical_impute_strategy=categorical_impute,
                encoding_method=encoding_method,
                scaler_method=scaler_method,
            )
            st.session_state.prep_result = prep_res
            st.session_state.pca_result = compute_pca_projection(
                prep_res.X_processed, prep_res.feature_names
            )
            # Clear previous clustering labels since feature matrix changed
            st.session_state.active_clustering = None
            st.session_state.hierarchical_artifacts = None
            st.success(
                "Preprocessing complete! Visit Clustering & PCA to run K-Means, DBSCAN, or Hierarchical clustering.",
                title="Pipeline ready",
                icon=":material/check_circle:",
            )
        except Exception as exc:
            st.error(f"Preprocessing error: {exc}", icon=":material/error:")

# Display latest preprocessing summary
prep_result = st.session_state.get("prep_result")
if prep_result is not None:
    summary = prep_result.summary
    with st.container(border=True):
        st.subheader("Preprocessed feature matrix summary", icon=":material/insights:")
        s_cols = st.columns(4)
        s_cols[0].metric(
            "Prepared rows",
            f"{summary['output_rows']:,}",
            delta=f"-{summary['rows_dropped']} dropped"
            if summary["rows_dropped"] > 0
            else "0 rows dropped",
            delta_color="off",
            border=True,
            height="stretch",
        )
        s_cols[1].metric(
            "Missing cells resolved",
            f"{summary['missing_cells_before']} → {summary['missing_cells_after']}",
            border=True,
            height="stretch",
        )
        s_cols[2].metric(
            "Encoded feature width",
            f"{summary['encoded_feature_count']} dims",
            delta=f"From {summary['selected_feature_count']} raw features",
            delta_color="off",
            border=True,
            height="stretch",
        )
        s_cols[3].metric(
            "Scaling & encoding",
            summary["scaler_method"],
            delta=summary["encoding_method"],
            delta_color="off",
            border=True,
            height="stretch",
        )

        scaled_preview = pd.DataFrame(
            prep_result.X_processed[:25],
            columns=prep_result.feature_names,
        ).round(3)
        st.dataframe(
            scaled_preview,
            hide_index=True,
            alt="Preview of the first 25 preprocessed and scaled feature vectors",
        )
