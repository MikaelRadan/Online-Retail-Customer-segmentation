# 🛒 Retail Pulse — Online Retail Customer Segmentation

**End-to-end two-stage Machine Learning pipeline and interactive Dark Bento Streamlit dashboard for online retail customer segmentation and anomaly quarantine.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://online-retail-customer-segmentation-mr.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.9.0-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-10B981)

🔗 **Live Web Application:** [Retail Pulse — Customer Segmentation Platform](https://online-retail-customer-segmentation-mr.streamlit.app/)  
📄 **Deep-Dive Documentation:** [Engineering & Technical Report (`TECHNICAL_REPORT.md`)](TECHNICAL_REPORT.md)  
📓 **End-to-End Analysis:** [20-Cell Reproducible Notebook (`notebooks/customer-segmentation.ipynb`)](notebooks/customer-segmentation.ipynb)

This repository is organized into two integrated parts:

* **Part 1 — Machine Learning Pipeline & Notebook (`notebooks/customer-segmentation.ipynb`):** Leakage-free RFM+ feature engineering, Stage-1 `IsolationForest` wholesale quarantine, Stage-2 `K-Means (K=4)` benchmarked against `GMM` & `Agglomerative Ward`, Multi-Seed/Bootstrap `ARI` stability validation, and self-contained `.joblib` serialization.
* **Part 2 — Retail Pulse Command Center (`app/app.py`):** Interactive dark Bento Grid web dashboard supporting single-customer What-If simulations, batch CSV scoring with OOD guardrails, Pareto revenue analytics, and row-by-row account exploration.

---

## 📌 Executive Highlights

| Analytical Dimension | Verified Benchmark Result |
| :--- | :--- |
| **Dataset Scope** | **541,909** raw UCI UK e-commerce rows → **391,153** clean purchases → **4,334** verified customers (`6` RFM+ features) |
| **Skewness Correction** | `np.log1p` + `StandardScaler` inside `Pipeline` (`AvgBasketValue` skew: **`41.46 → 0.28`**, `Monetary`: **`19.58 → 0.40`**) |
| **Stage-1 Anomaly Gate** | `IsolationForest(contamination=0.02)` quarantines **87 accounts (`2.01%`)** generating **`35.29%` (£3.08M)** of revenue |
| **Stage-2 Benchmarking** | Full-6D `K-Means (K=4)` (**Silhouette `0.2529`**, `CH 1,718.5`) outperforms **`GMM`** (`0.1865`) &amp; **`Agglomerative Ward`** (`0.2341`) |
| **Collinearity Ablation** | Explicit `6D vs. 5D` check (dropping `AvgBasketValue`): **`ARI = 0.6351`** quantifying basket-value weighting |
| **Stability Audit** | **Multi-Seed Mean ARI = `0.9967`** (5 seeds) • **Bootstrap Mean ARI = `0.9349`** (20 iterations, Min `0.8702`) |
| **Pareto Revenue Impact** | Top 2 tiers (**`27.85%`** of buyers) generate **`78.24%` (£6.84M)** of verified store revenue |
| **Production Packaging** | Single **`337.2 KB`** `.joblib` artifact embedding `store_benchmark` &amp; `p95_monetary` (`£5,735.22`), live `SHA-256`, &amp; OOD guardrails |

---

## 🖥️ Interactive Web Application (`Retail Pulse`)

Built with **Streamlit + Plotly** in a matte obsidian **Bento Grid** layout, the app reads training baselines directly from the serialized `.joblib` bundle (zero hardcoded thresholds) and supports both numeric and alphanumeric enterprise `CustomerID`s (e.g., `CUST-1042`):

* **👤 Page 1 — Single Customer Predictor:** Real-time two-stage inference with 5 one-click UCI presets, benchmark delta pills against the **UCI Store Baseline**, interactive **Plotly Radar Fingerprint**, 6D **Centroid Distance Chart**, and a **Vectorized Batch What-If Simulator** calculating exact order/cancellation targets for segment upgrades.
* **📂 Page 2 — Batch Segmentation Dashboard:** CSV upload + 15-customer UCI demo batch, persistent **OOD Guardrail** alerts, executive KPI strip, animated gradient **Segment Performance** bars, interactive log-scale **Customer Map** &amp; **Pareto Curve**, and one-click **Enriched CSV Export**.
* **📊 Page 3 — Customer Explorer:** Segment filtering and account-level drill-down with dual benchmarking (uploaded **Batch Baseline** + **UCI Store Baseline**) and boundary margin risk audit.
* **📘 Page 4 — User Guide & Model Specs:** Reference UCI persona table, verified ARI &amp; algorithm benchmarks, honest limitations, and live `SHA-256` artifact integrity verification.

<p align="center">
  <img src="images/app%20(1).png" alt="Retail Pulse Interactive Dashboard — View 1" width="96%"/>
</p>
<p align="center">
  <img src="images/app%20(2).png" alt="Retail Pulse Interactive Dashboard — View 2" width="96%"/>
</p>
<p align="center">
  <img src="images/app%20(3).png" alt="Retail Pulse Interactive Dashboard — View 3" width="96%"/>
</p>

---

## ⚙️ Two-Stage Architecture & Empirical Validation

```text
Raw Customer RFM+ Input (6 Features)
        │
        ▼
[ OOD & Schema Guardrails ] ──► Blocks invalid/out-of-range rows & enforces feature_names_in_
        │
        ▼
[ Stage 1: log1p → StandardScaler → IsolationForest (2%) ]
        ├── Flag = -1 ──► 💎 VIP Wholesale / Anomalies (87 accounts | 35.29% Revenue)
        │
        └── Flag = +1 ──► [ Stage 2: log1p → StandardScaler → Full-6D K-Means (K=4) ]
                                │
                                ▼
                     build_persona_map() (Seed-Invariant Dynamic Mapping)
                       ├── 🏆 Loyal Champions          (25.84% buyers | 42.95% revenue)
                       ├── ⚡ Steady Core Shoppers     (32.26% buyers | 12.26% revenue)
                       ├── ⚠️ High-Return / Risky      (16.27% buyers |  7.18% revenue | 39% cancel)
                       └── 🌙 Hibernating / Low-Value  (23.63% buyers |  2.33% revenue)
```

### Stage-2 Algorithm Comparison & Collinearity Ablation (Cell 14)

| Benchmark Experiment | Silhouette (↑) | Davies-Bouldin (↓) | Calinski-Harabasz (↑) | ARI vs. 6D K-Means |
| :--- | :---: | :---: | :---: | :---: |
| **K-Means (`6D, K=4`, Selected)** | **`0.2529`** | `1.2722` | **`1,718.5`** | `1.0000` |
| **Agglomerative Clustering (`Ward`)** | `0.2341` | **`1.2636`** | `1,516.4` | `0.5809` |
| **Gaussian Mixture Model (`GMM`, Full)** | `0.1865` | `1.5596` | `1,199.5` | `0.3917` |
| *Ablation: K-Means (`5D`, no `AvgBasketValue`)* | *`0.2839`* | *`1.1597`* | *`2,216.5`* | ***`0.6351`*** |

---

## 📊 Key Analytical Visuals (From 20-Cell Notebook)

<details>
<summary><strong>Click to view all 6 diagnostic, clustering &amp; Pareto charts</strong></summary>

1. **Skewness Correction (`np.log1p`):** `AvgBasketValue` skew drops from `41.46` to `0.28`.
   ![Skewness Correction](images/skewness_before_after_log1p.png)
2. **Feature Correlations & PCA Variance:** `PC1–PC3` explain `85.29%` variance; `PC6 = 0.05%` reveals log-space basket collinearity.
   ![Correlation and PCA](images/correlation_and_pca_variance.png)
3. **Stage-1 Anomaly Quarantine (2D PCA & Log-Log Space):** Isolates extreme B2B wholesale accounts before clustering.
   ![Anomaly Detection](images/anomaly_detection_pca.png)
4. **Hyperparameter Tuning (`K = 2..8`):** Sharpest relative Elbow bend at `K = 4` (`16.74%` inertia drop).
   ![Elbow and Silhouette](images/kmeans_elbow_and_silhouette.png)
5. **Stage-2 Retail Clusters & Learned Centroids:** 4 distinct behavioral personas projected onto 2D PCA &amp; Recency/Monetary space.
   ![Customer Clusters](images/customer_clusters_pca.png)
6. **Pareto Revenue Concentration & Snake Plot:** `27.85%` of buyers drive `78.24%` of store revenue.
   ![Persona Profiles and Pareto](images/persona_profiles_and_pareto.png)

</details>

---

## 🔬 Honest Methodological Limitations

* **Gross Completed Spend vs. Full Order Reversals (`CustomerID 12346` & `16446`):** Cancelled invoices (`C` prefix) were separated to engineer `CancelRate`, so `Monetary` captures **Gross Completed Spend** without netting matched credit notes upstream. Famous UCI full-reversal accounts (`12346` at `£77,183.60` / `50%` cancel; `16446` at `£168,472.50` / `33%` cancel) remain quarantined in Stage 1 (`VIP Wholesale / Anomalies`); production ERP systems should reconcile credit notes prior to aggregation.
* **Implicit Weighting from `AvgBasketValue`:** Because `log(AvgBasketValue) ≈ log(Monetary) - log(Frequency)` (`PC6 = 0.05%`), keeping all 6 features gives basket economics slightly higher effective weight in Euclidean distance (quantified via the `6D vs. 5D` ablation: `ARI = 0.6351`).
* **Continuous Overlap & Borderline Customers:** `Silhouette = 0.2529` reflects realistic continuous retail behavior; **`8.19%` (`348` accounts)** sit within `< 0.15` centroid margin and are explicitly flagged in both the notebook and dashboard.
* **Dataset Scope & Causality:** `24.93%` of raw rows lacked `CustomerID` (guest checkouts), `89.19%` of transactions occurred in the UK (2010–2011), and clustering is descriptive—requiring controlled A/B tests to validate incremental campaign lift.

---

## 🗂️ Repository Structure

```text
Online-Retail-Customer-segmentation/
├── app/
│   └── app.py                                # 4-page Dark Bento Streamlit + Plotly web application
├── data/
│   └── online_retail.csv                     # UCI Online Retail dataset (Chen et al., 2012)
├── images/
│   ├── MR_logo_clean.png                     # Custom brand crest
│   ├── app (1).png                           # Web app screenshot 1
│   ├── app (2).png                           # Web app screenshot 2
│   ├── app (3).png                           # Web app screenshot 3
│   ├── skewness_before_after_log1p.png       # Phase 2: Raw vs. log1p distributions
│   ├── correlation_and_pca_variance.png      # Phase 2: Correlation heatmap & PCA scree
│   ├── anomaly_detection_pca.png             # Phase 3: Stage-1 isolated anomalies
│   ├── kmeans_elbow_and_silhouette.png       # Phase 4: K=2..8 tuning curves
│   ├── customer_clusters_pca.png             # Phase 4: Final clusters & centroids
│   └── persona_profiles_and_pareto.png       # Phase 5: Pareto concentration & Snake Plot
├── models/
│   └── customer_segmentation_pipeline.joblib # Compressed 337.2 KB two-stage bundle + baselines
├── notebooks/
│   └── customer-segmentation.ipynb           # Full 20-cell reproducible ML workflow
├── .gitignore                                # Excludes .venv, .vscode, cache & OS files
├── LICENSE                                   # MIT License
├── README.md                                 # Project overview & quickstart guide
├── TECHNICAL_REPORT.md                       # Full 7-section methodological & engineering report
└── requirements.txt                          # Exact pinned dependencies (==)
```

---

## ⚡ Quickstart & Local Setup

1. **Clone the repository:**
```bash
git clone [https://github.com/MikaelRadan/Online-Retail-Customer-segmentation.git](https://github.com/MikaelRadan/Online-Retail-Customer-segmentation.git)
cd Online-Retail-Customer-segmentation
```

2. **Install version-locked dependencies:**
```bash
pip install -r requirements.txt
```

3. **Launch the interactive web application:**
```bash
python -m streamlit run app/app.py
```

---

<div align="center">
  <img src="images/MR_logo_clean.png" alt="Mikail Radan Logo" width="48"/>
  <br/>
  <sub>Dataset Source: <a href="https://archive.ics.uci.edu/dataset/352/online+retail">UCI Machine Learning Repository — Online Retail (Chen et al., 2012)</a> • Built by <strong>Mikail Radan</strong></sub>
</div>
