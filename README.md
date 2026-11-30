# SOCAssess — Security-Alert Clustering for SOC Review

SOCAssess is an interactive **Unsupervised Machine Learning** dashboard built with **Streamlit** to help Security Operations Center (SOC) analysts explore recurring alert patterns, detect anomalous telemetry outliers, and export cluster-labeled reports for review.

> **Disclaimer:** SOCAssess is an academic demonstration prototype. It uses synthetic demonstration data by default, does not connect to live SIEM/EDR/network security systems, and is **not** an official NCIIPC application.

---

## Key Features

- **Dark Cybersecurity Dashboard**: Configured natively via `.streamlit/config.toml` with clean sidebar navigation (`st.navigation` / `st.Page`), KPI cards, and interactive dark-themed Altair & Plotly visualizations.
- **Synthetic Alert Generator & CSV Upload**: Ships with a bundled 300-alert synthetic security-alert dataset (`data/sample_security_alerts.csv`) across 5 behavioral attack archetypes (*Brute Force*, *Port Scan*, *Data Exfiltration*, *Malware Beacon*, *Policy Anomaly*) plus rare outliers, or lets you upload any custom CSV file.
- **Configurable Preprocessing Pipeline**: Handles missing values (median, mean, most frequent, constant, or row dropping), categorical encoding (`One-Hot` or `Ordinal`), and feature scaling (`StandardScaler`, `MinMaxScaler`, `RobustScaler`, or `None`).
- **K-Means Clustering**: Interactive `k` tuning supported by **Elbow Method (Inertia / WCSS)**, **Silhouette Score**, and **Davies-Bouldin Index** diagnostics.
- **DBSCAN Clustering**: Density-based clustering with adjustable `eps`, `min_samples`, distance metric (`euclidean`, `manhattan`, `cosine`), sorted **k-Distance** helper plot, and automatic Noise (`-1`) outlier isolation.
- **Hierarchical Agglomerative Clustering**: Configurable linkage (`ward`, `complete`, `average`, `single`), distance metrics, and an interactive **Dendrogram** with cluster cut-threshold visualization.
- **2D PCA Projection**: Projects high-dimensional preprocessed features onto 2 Principal Components with explained variance metrics and feature loading charts.
- **Cluster Profiles & CSV Reports**: Displays alert severity distributions, standardized z-score feature heatmaps, automated triage signatures, per-cluster drill-down tables, and downloadable CSV reports containing assigned cluster labels and PCA coordinates.

---

## Project Structure

```text
int396/
├── app.py                        # Streamlit entry point & sidebar navigation
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation
├── .streamlit/
│   └── config.toml               # Dark cybersecurity theme configuration
├── data/
│   └── sample_security_alerts.csv # Bundled synthetic demonstration alerts
├── app_pages/
│   ├── dashboard.py              # Security Operations Overview page
│   ├── dataset.py                # Dataset upload, synthetic generator & preprocessing
│   ├── clustering.py             # K-Means, DBSCAN, Hierarchical & 2D PCA workbench
│   ├── profiles.py               # Cluster profiles, severity charts & CSV exports
│   └── about.py                  # Methodology, algorithm table & disclaimers
├── src/
│   ├── __init__.py
│   ├── data_generator.py         # Synthetic SOC alert generator
│   ├── preprocessing.py          # Imputation, encoding & scaling pipeline
│   ├── clustering.py             # Clustering algorithms, PCA & profile builder
│   ├── visualizations.py         # Dark-themed Altair & Plotly chart builders
│   └── state.py                  # Session state & caching helpers
└── tests/
    ├── test_core.py              # Unit tests for data, preprocessing, clustering & PCA
    └── test_app.py               # Streamlit AppTest multipage integration tests
```

---

## Setup & Running Locally

1. **Activate your Python virtual environment** (or create one):

   ```powershell
   # Windows PowerShell (using existing .venv)
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies** (if not already installed):

   ```powershell
   pip install -r requirements.txt
   ```

3. **Run the Streamlit application**:

   ```powershell
   streamlit run app.py
   ```

4. **Run the automated test suite**:

   ```powershell
   python -m unittest discover -s tests -v
   ```
