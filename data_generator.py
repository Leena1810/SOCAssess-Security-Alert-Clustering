"""Synthetic security-alert dataset generator for SOCAssess demonstrations."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

DEFAULT_DATASET_PATH: Final[Path] = (
    Path(__file__).resolve().parent.parent / "data" / "sample_security_alerts.csv"
)

ARCHETYPES: Final[dict[str, dict[str, object]]] = {
    "Brute Force": {
        "weight": 0.24,
        "ports": [22, 3389, 21, 445],
        "protocols": ["SSH", "TCP", "SMB"],
        "severities": ["Medium", "High", "Critical"],
        "severity_probs": [0.25, 0.50, 0.25],
        "asset_criticalities": ["Medium", "High", "Crown Jewel"],
        "asset_probs": [0.35, 0.45, 0.20],
        "bytes_mean": 4_200.0,
        "bytes_std": 1_500.0,
        "packets_mean": 140.0,
        "packets_std": 40.0,
        "failed_mean": 68.0,
        "failed_std": 18.0,
        "duration_mean": 48.0,
        "duration_std": 15.0,
        "risk_mean": 74.0,
        "risk_std": 9.0,
        "geo_mean": 6.8,
        "geo_std": 1.3,
    },
    "Port Scan": {
        "weight": 0.22,
        "ports": [80, 443, 8080, 23, 3306, 5432],
        "protocols": ["TCP", "UDP"],
        "severities": ["Low", "Medium", "High"],
        "severity_probs": [0.40, 0.48, 0.12],
        "asset_criticalities": ["Low", "Medium", "High"],
        "asset_probs": [0.40, 0.45, 0.15],
        "bytes_mean": 1_200.0,
        "bytes_std": 450.0,
        "packets_mean": 920.0,
        "packets_std": 210.0,
        "failed_mean": 12.0,
        "failed_std": 6.0,
        "duration_mean": 14.0,
        "duration_std": 6.0,
        "risk_mean": 46.0,
        "risk_std": 10.0,
        "geo_mean": 5.2,
        "geo_std": 1.5,
    },
    "Data Exfiltration": {
        "weight": 0.17,
        "ports": [443, 8443, 22, 53],
        "protocols": ["HTTPS", "SSH", "DNS"],
        "severities": ["High", "Critical"],
        "severity_probs": [0.32, 0.68],
        "asset_criticalities": ["High", "Crown Jewel"],
        "asset_probs": [0.35, 0.65],
        "bytes_mean": 88_000.0,
        "bytes_std": 18_000.0,
        "packets_mean": 2_400.0,
        "packets_std": 520.0,
        "failed_mean": 2.0,
        "failed_std": 1.5,
        "duration_mean": 310.0,
        "duration_std": 75.0,
        "risk_mean": 89.0,
        "risk_std": 6.0,
    },
    "Malware Beacon": {
        "weight": 0.19,
        "ports": [443, 8080, 53, 8443],
        "protocols": ["HTTPS", "HTTP", "DNS"],
        "severities": ["Medium", "High", "Critical"],
        "severity_probs": [0.18, 0.54, 0.28],
        "asset_criticalities": ["Medium", "High", "Crown Jewel"],
        "asset_probs": [0.30, 0.45, 0.25],
        "bytes_mean": 16_500.0,
        "bytes_std": 4_200.0,
        "packets_mean": 380.0,
        "packets_std": 90.0,
        "failed_mean": 4.0,
        "failed_std": 2.5,
        "duration_mean": 195.0,
        "duration_std": 40.0,
        "risk_mean": 81.0,
        "risk_std": 7.5,
        "geo_mean": 8.1,
        "geo_std": 1.0,
    },
    "Policy Anomaly": {
        "weight": 0.18,
        "ports": [80, 443, 3306, 445],
        "protocols": ["HTTP", "HTTPS", "SMB", "TCP"],
        "severities": ["Low", "Medium"],
        "severity_probs": [0.58, 0.42],
        "asset_criticalities": ["Low", "Medium", "High"],
        "asset_probs": [0.48, 0.37, 0.15],
        "bytes_mean": 7_500.0,
        "bytes_std": 2_400.0,
        "packets_mean": 95.0,
        "packets_std": 30.0,
        "failed_mean": 6.0,
        "failed_std": 3.5,
        "duration_mean": 32.0,
        "duration_std": 12.0,
        "risk_mean": 31.0,
        "risk_std": 8.5,
        "geo_mean": 2.4,
        "geo_std": 1.1,
    },
}


def generate_synthetic_alerts(
    n_alerts: int = 300,
    seed: int = 42,
    missing_rate: float = 0.03,
) -> pd.DataFrame:
    """Generate a synthetic, non-operational SOC security-alert dataset.

    All IP addresses use RFC 5737 documentation ranges or RFC 1918 private blocks.
    Small amounts of missing values and rare anomalous outliers are included to
    demonstrate preprocessing and density-based outlier detection (DBSCAN).
    """
    if n_alerts < 30:
        raise ValueError("n_alerts must be at least 30 for meaningful clustering.")

    rng = np.random.default_rng(seed)
    category_names = list(ARCHETYPES.keys())
    weights = np.array([float(ARCHETYPES[c]["weight"]) for c in category_names])
    weights = weights / weights.sum()

    # Reserve ~3% of alerts as rare behavioral outliers for DBSCAN demonstration
    n_outliers = max(4, int(round(n_alerts * 0.03)))
    n_regular = n_alerts - n_outliers
    sampled_categories = rng.choice(category_names, size=n_regular, p=weights)

    ip_prefixes = ["198.51.100", "203.0.113", "192.0.2", "10.24.18", "10.40.92"]
    base_time = pd.Timestamp("2026-11-01T00:00:00Z")

    rows: list[dict[str, object]] = []
    for idx, cat in enumerate(sampled_categories):
        cfg = ARCHETYPES[str(cat)]
        # Exfiltration did not specify geo_mean explicitly; default to high external risk
        geo_mean = float(cfg.get("geo_mean", 7.4))
        geo_std = float(cfg.get("geo_std", 1.2))

        bytes_val = max(120.0, float(rng.normal(cfg["bytes_mean"], cfg["bytes_std"])))
        packets_val = max(5, int(round(rng.normal(cfg["packets_mean"], cfg["packets_std"]))))
        failed_val = max(0, int(round(rng.normal(cfg["failed_mean"], cfg["failed_std"]))))
        duration_val = max(1.0, float(rng.normal(cfg["duration_mean"], cfg["duration_std"])))
        risk_val = float(np.clip(rng.normal(cfg["risk_mean"], cfg["risk_std"]), 5.0, 99.0))
        geo_val = float(np.clip(rng.normal(geo_mean, geo_std), 0.2, 10.0))

        prefix = str(rng.choice(ip_prefixes))
        last_octet = int(rng.integers(10, 250))

        rows.append(
            {
                "alert_id": f"ALT-{10001 + idx}",
                "timestamp": (
                    base_time + pd.Timedelta(minutes=int(rng.integers(0, 14 * 24 * 60)))
                ).isoformat(),
                "source_ip": f"{prefix}.{last_octet}",
                "dest_port": int(rng.choice(cfg["ports"])),
                "protocol": str(rng.choice(cfg["protocols"])),
                "alert_category": str(cat),
                "severity": str(rng.choice(cfg["severities"], p=cfg["severity_probs"])),
                "asset_criticality": str(
                    rng.choice(cfg["asset_criticalities"], p=cfg["asset_probs"])
                ),
                "bytes_transferred": round(bytes_val, 1),
                "packet_count": packets_val,
                "failed_attempts": failed_val,
                "duration_sec": round(duration_val, 2),
                "risk_score": round(risk_val, 1),
                "geo_risk_index": round(geo_val, 2),
            }
        )

    # Append rare synthetic outliers that sit away from core clusters
    for j in range(n_outliers):
        idx = n_regular + j
        rows.append(
            {
                "alert_id": f"ALT-{10001 + idx}",
                "timestamp": (
                    base_time + pd.Timedelta(minutes=int(rng.integers(0, 14 * 24 * 60)))
                ).isoformat(),
                "source_ip": f"203.0.113.{int(rng.integers(200, 254))}",
                "dest_port": int(rng.choice([4444, 9001, 31337])),
                "protocol": str(rng.choice(["TCP", "UDP", "DNS"])),
                "alert_category": str(rng.choice(["Data Exfiltration", "Malware Beacon"])),
                "severity": "Critical",
                "asset_criticality": "Crown Jewel",
                "bytes_transferred": round(float(rng.uniform(135_000, 195_000)), 1),
                "packet_count": int(rng.integers(3_600, 5_200)),
                "failed_attempts": int(rng.integers(95, 145)),
                "duration_sec": round(float(rng.uniform(460, 650)), 2),
                "risk_score": round(float(rng.uniform(94.0, 99.5)), 1),
                "geo_risk_index": round(float(rng.uniform(9.2, 10.0)), 2),
            }
        )

    df = pd.DataFrame(rows)
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["alert_id"] = [f"ALT-{10001 + i}" for i in range(len(df))]

    if missing_rate > 0:
        for col in ["bytes_transferred", "failed_attempts", "risk_score", "asset_criticality"]:
            mask = rng.random(len(df)) < missing_rate
            if mask.any():
                df.loc[mask, col] = np.nan

    return df


def ensure_default_dataset(path: Path = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Load the bundled synthetic sample CSV, generating it if missing."""
    if path.exists():
        return pd.read_csv(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_alerts(n_alerts=300, seed=42, missing_rate=0.03)
    df.to_csv(path, index=False)
    return df
