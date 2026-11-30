"""Unit tests for synthetic data generation, preprocessing, clustering, and PCA."""

from __future__ import annotations

import unittest

import numpy as np

from src.clustering import (
    build_cluster_profiles,
    compute_k_distance,
    compute_kmeans_diagnostics,
    compute_pca_projection,
    run_agglomerative,
    run_dbscan,
    run_kmeans,
)
from src.data_generator import generate_synthetic_alerts
from src.preprocessing import inspect_dataset, preprocess_data, suggest_feature_columns


class TestSOCAssessCore(unittest.TestCase):
    def setUp(self) -> None:
        self.df = generate_synthetic_alerts(n_alerts=150, seed=7, missing_rate=0.05)
        self.features = suggest_feature_columns(self.df)
        self.prep = preprocess_data(
            self.df,
            selected_features=self.features,
            numeric_impute_strategy="median",
            categorical_impute_strategy="most_frequent",
            encoding_method="One-Hot",
            scaler_method="StandardScaler",
        )

    def test_synthetic_data_and_schema(self) -> None:
        self.assertEqual(len(self.df), 150)
        schema = inspect_dataset(self.df)
        self.assertIn("column", schema.columns)
        self.assertGreater(int(self.df.isna().sum().sum()), 0)

    def test_preprocessing_eliminates_missing_values(self) -> None:
        self.assertEqual(self.prep.summary["missing_cells_after"], 0)
        self.assertFalse(np.isnan(self.prep.X_processed).any())
        self.assertEqual(self.prep.X_processed.shape[0], len(self.prep.cleaned_df))

    def test_preprocessing_drop_rows_and_ordinal_minmax(self) -> None:
        prep_drop = preprocess_data(
            self.df,
            selected_features=self.features,
            numeric_impute_strategy="drop_rows",
            categorical_impute_strategy="drop_rows",
            encoding_method="Ordinal",
            scaler_method="MinMaxScaler",
        )
        self.assertEqual(prep_drop.summary["missing_cells_after"], 0)
        self.assertLessEqual(len(prep_drop.cleaned_df), len(self.df))
        self.assertGreaterEqual(float(prep_drop.X_processed.min()), -1e-9)
        self.assertLessEqual(float(prep_drop.X_processed.max()), 1.0 + 1e-9)

    def test_kmeans_diagnostics_and_clustering(self) -> None:
        diag = compute_kmeans_diagnostics(self.prep.X_processed, k_min=2, k_max=6)
        self.assertEqual(list(diag["k"]), [2, 3, 4, 5, 6])
        self.assertTrue((diag["inertia"].diff().dropna() <= 0).all())

        res = run_kmeans(self.prep.X_processed, n_clusters=5)
        self.assertEqual(res.n_clusters, 5)
        self.assertIsNotNone(res.silhouette)

    def test_dbscan_and_k_distance(self) -> None:
        kdist = compute_k_distance(self.prep.X_processed, k=5)
        self.assertEqual(len(kdist), len(self.prep.X_processed))
        self.assertTrue((kdist["k_distance"].diff().dropna() >= -1e-9).all())

        res = run_dbscan(self.prep.X_processed, eps=1.5, min_samples=5)
        self.assertEqual(len(res.labels), len(self.prep.X_processed))
        self.assertGreaterEqual(res.n_noise, 0)

    def test_hierarchical_and_pca_and_profiles(self) -> None:
        res, Z, cut_height = run_agglomerative(
            self.prep.X_processed, n_clusters=4, linkage="ward"
        )
        self.assertEqual(res.n_clusters, 4)
        self.assertEqual(Z.shape, (len(self.prep.X_processed) - 1, 4))
        self.assertIsNotNone(cut_height)

        pca = compute_pca_projection(self.prep.X_processed, self.prep.feature_names)
        self.assertEqual(pca.coords.shape, (len(self.prep.X_processed), 2))
        self.assertAlmostEqual(
            sum(pca.explained_variance_ratio), pca.cumulative_variance, places=6
        )

        labeled = self.prep.cleaned_df.copy()
        labeled["cluster_id"] = res.labels
        profiles, zscores = build_cluster_profiles(
            labeled,
            cluster_id_col="cluster_id",
            numeric_cols=self.prep.numeric_features,
            severity_col="severity",
            category_col="alert_category",
        )
        self.assertEqual(len(profiles), 4)
        self.assertFalse(zscores.empty)


if __name__ == "__main__":
    unittest.main()
