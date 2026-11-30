"""Data inspection, missing-value handling, encoding, and scaling for SOCAssess."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

IDENTIFIER_LIKE_COLUMNS = {
    "alert_id",
    "id",
    "event_id",
    "timestamp",
    "created_at",
    "date",
    "time",
    "source_ip",
    "src_ip",
    "dest_ip",
    "dst_ip",
    "ip_address",
}

POST_HOC_EVAL_COLUMNS = {
    "alert_category",
    "category",
    "label",
    "attack_type",
}


@dataclass(frozen=True)
class PreprocessingResult:
    """Structured output from the unsupervised ML preprocessing pipeline."""

    X_processed: np.ndarray
    feature_names: list[str]
    cleaned_df: pd.DataFrame
    selected_features: list[str]
    numeric_features: list[str]
    categorical_features: list[str]
    summary: dict[str, Any]


def inspect_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Build a column-level schema, dtype, missingness, and cardinality summary."""
    total_rows = max(len(df), 1)
    records = []
    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        is_num = bool(pd.api.types.is_numeric_dtype(series))
        records.append(
            {
                "column": col,
                "kind": "Numeric" if is_num else "Categorical / Text",
                "dtype": str(series.dtype),
                "missing_count": missing_count,
                "missing_pct": round((missing_count / total_rows) * 100.0, 2),
                "unique_values": int(series.nunique(dropna=True)),
            }
        )
    return pd.DataFrame(records)


def suggest_feature_columns(
    df: pd.DataFrame,
    include_post_hoc_labels: bool = False,
) -> list[str]:
    """Recommend clustering features, excluding IDs, timestamps, and high-cardinality text."""
    suggested: list[str] = []
    n_rows = max(len(df), 1)

    for col in df.columns:
        col_lower = col.strip().lower()
        if col_lower in IDENTIFIER_LIKE_COLUMNS:
            continue
        if not include_post_hoc_labels and col_lower in POST_HOC_EVAL_COLUMNS:
            continue

        series = df[col]
        if pd.api.types.is_numeric_dtype(series):
            # Skip monotonic or all-null numeric IDs
            if series.dropna().nunique() > 1:
                suggested.append(col)
        else:
            nunique = series.dropna().nunique()
            # Include meaningful categorical columns with reasonable cardinality
            if 2 <= nunique <= min(25, max(2, n_rows // 3)):
                suggested.append(col)

    return suggested


def detect_column_by_candidates(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Return the first matching column name (case-insensitive) from candidates."""
    lower_map = {col.lower(): col for col in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _build_scaler(scaler_method: str):
    if scaler_method == "StandardScaler":
        return StandardScaler()
    if scaler_method == "MinMaxScaler":
        return MinMaxScaler()
    if scaler_method == "RobustScaler":
        return RobustScaler()
    if scaler_method == "None":
        return "passthrough"
    raise ValueError(f"Unsupported scaler_method: {scaler_method}")


def preprocess_data(
    df: pd.DataFrame,
    selected_features: list[str],
    numeric_impute_strategy: str = "median",
    categorical_impute_strategy: str = "most_frequent",
    encoding_method: str = "One-Hot",
    scaler_method: str = "StandardScaler",
) -> PreprocessingResult:
    """Apply missing-value handling, categorical encoding, and feature scaling.

    Returns a PreprocessingResult with the transformed matrix, feature names,
    aligned original dataframe rows, and summary telemetry.
    """
    if not selected_features:
        raise ValueError("Select at least one feature column before preprocessing.")

    missing_cols = [c for c in selected_features if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Selected columns missing from dataset: {missing_cols}")

    working_df = df.copy()
    initial_rows = len(working_df)
    missing_cells_before = int(working_df[selected_features].isna().sum().sum())

    # Classify selected columns by dtype
    numeric_features = [
        c for c in selected_features if pd.api.types.is_numeric_dtype(working_df[c])
    ]
    categorical_features = [c for c in selected_features if c not in numeric_features]

    # Coerce categorical columns cleanly to object strings where non-null
    for col in categorical_features:
        working_df[col] = working_df[col].astype("object")

    # Optional row-drop strategy before sklearn pipeline
    drop_mask = pd.Series(False, index=working_df.index)
    if numeric_impute_strategy == "drop_rows" and numeric_features:
        drop_mask = drop_mask | working_df[numeric_features].isna().any(axis=1)
    if categorical_impute_strategy == "drop_rows" and categorical_features:
        drop_mask = drop_mask | working_df[categorical_features].isna().any(axis=1)

    if drop_mask.any():
        working_df = working_df.loc[~drop_mask].reset_index(drop=True)
    else:
        working_df = working_df.reset_index(drop=True)

    if len(working_df) < 5:
        raise ValueError(
            "Fewer than 5 rows remain after missing-value filtering. "
            "Choose an imputation strategy instead of dropping rows."
        )

    transformers = []

    if numeric_features:
        num_steps: list[tuple[str, Any]] = []
        if numeric_impute_strategy != "drop_rows":
            num_steps.append(
                ("imputer", SimpleImputer(strategy=numeric_impute_strategy))
            )
        scaler = _build_scaler(scaler_method)
        if scaler != "passthrough":
            num_steps.append(("scaler", scaler))
        elif not num_steps:
            num_steps.append(("passthrough", "passthrough"))
        transformers.append(("num", Pipeline(num_steps), numeric_features))

    if categorical_features:
        cat_steps: list[tuple[str, Any]] = []
        if categorical_impute_strategy == "constant":
            cat_steps.append(
                ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown"))
            )
        elif categorical_impute_strategy != "drop_rows":
            cat_steps.append(
                ("imputer", SimpleImputer(strategy=categorical_impute_strategy))
            )

        if encoding_method == "One-Hot":
            cat_steps.append(
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                )
            )
        elif encoding_method == "Ordinal":
            cat_steps.append(
                (
                    "encoder",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value", unknown_value=-1
                    ),
                )
            )
        else:
            raise ValueError(f"Unsupported encoding_method: {encoding_method}")

        cat_scaler = _build_scaler(scaler_method)
        if cat_scaler != "passthrough":
            cat_steps.append(("scaler", cat_scaler))

        transformers.append(("cat", Pipeline(cat_steps), categorical_features))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )

    X_raw = working_df[selected_features]
    X_processed = np.asarray(preprocessor.fit_transform(X_raw), dtype=float)

    try:
        feature_names = [str(name) for name in preprocessor.get_feature_names_out()]
    except Exception:
        feature_names = [f"feature_{i}" for i in range(X_processed.shape[1])]

    summary = {
        "input_rows": initial_rows,
        "output_rows": len(working_df),
        "rows_dropped": initial_rows - len(working_df),
        "missing_cells_before": missing_cells_before,
        "missing_cells_after": int(np.isnan(X_processed).sum()),
        "selected_feature_count": len(selected_features),
        "encoded_feature_count": int(X_processed.shape[1]),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "numeric_impute_strategy": numeric_impute_strategy,
        "categorical_impute_strategy": categorical_impute_strategy,
        "encoding_method": encoding_method,
        "scaler_method": scaler_method,
    }

    return PreprocessingResult(
        X_processed=X_processed,
        feature_names=feature_names,
        cleaned_df=working_df,
        selected_features=list(selected_features),
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        summary=summary,
    )
