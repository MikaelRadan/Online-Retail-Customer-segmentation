# 🛒 Retail Pulse: An End-to-End, Two-Stage Unsupervised Machine Learning Architecture for Customer Segmentation

**Author:** Mikail Radan  
**Domain:** Customer Analytics, Behavioral Segmentation & Applied Unsupervised Machine Learning  
**Dataset:** UCI Online Retail Transactional Dataset (2010–2011, UK-based E-Commerce — Chen et al., 2012)  
**Primary Stack:** Python (3.11+), Scikit-Learn (1.9.0), Pandas (2.3.3), NumPy (2.3.4), Matplotlib (3.11.1), Seaborn (0.13.2), Joblib (1.5.3), Streamlit (1.67.0), Plotly (7.1.0)

---

## 📌 Executive Summary

Customer segmentation in online retail is an inherently noisy, heavy-tailed unsupervised learning problem: a small tier of high-volume wholesale buyers can severely distort distance-based clustering centroids, while operational risk behaviors such as elevated invoice cancellation rates are easily masked by standard Recency–Frequency–Monetary (RFM) summaries.

In this study, we design, benchmark, validate, serialize, and deploy an end-to-end two-stage Machine Learning architecture across **4,334 verified online retail customers** engineered into **6 behavioral RFM+ features**. By compressing extreme distributional skewness via `np.log1p` + `StandardScaler`, isolating extreme wholesale accounts and behavioral anomalies upfront with a **Stage-1 Isolation Forest gate (`contamination=0.02`)**, and partitioning the remaining **4,247 regular retail accounts** in the full 6D scaled space using **Stage-2 K-Means (`K=4`)** with dynamically derived, seed-invariant persona mapping, the framework uncovers **5 commercially distinct customer personas**.

Empirical Stage-2 benchmarking confirms that **K-Means (`Silhouette = 0.2529`, `CH = 1,718.5`)** outperforms both **Gaussian Mixture Models (`0.1865`, `1,199.5`)** and **Agglomerative Ward Clustering (`0.2341`, `1,516.4`)** in the 6D feature space, while a 6D vs. 5D collinearity ablation (`ARI = 0.6351`) explicitly quantifies the weighting role of `AvgBasketValue`. Validation further confirms high partition stability across random initializations (**Multi-Seed Mean ARI = `0.9967`** across 5 seeds) and resampling perturbations (**Bootstrap Mean ARI = `0.9349`**, Min ARI `0.8702` across 20 iterations). Commercially, just **27.85%** of buyers (*VIP Wholesale / Anomalies* + *Loyal Champions*) generate **78.24% (`£6.84M`)** of verified revenue. The serialized bundle (`337.2 KB`), embedding store baselines, P95 cutoffs, OOD guardrails, and runtime `SHA-256` hashing, powers a 4-page interactive **Streamlit + Plotly** analytics suite.

---

## 🎯 1. Problem Formulation & Evaluation Strategy

### 1.1 Behavioral Feature Taxonomy (RFM+)

Raw invoice-level retail records are aggregated into a customer-level analytical table of **4,334 verified accounts** described by **6 domain-engineered behavioral features** extending classical RFM to capture basket economics, catalog breadth, and return friction:

| Behavioral Pillar | Feature Name | Store Baseline (UCI Benchmark) | Commercial & Analytical Significance |
| :--- | :--- | :---: | :--- |
| **1. Lifecycle Engagement** | `Recency` | Median: `51` days | Days elapsed since the customer's most recent completed invoice; primary leading indicator of churn and dormancy. |
| **2. Purchase Habit** | `Frequency` | Median: `2` orders | Total count of distinct completed purchase invoices; separates one-off buyers from habitual repeat shoppers. |
| **3. Revenue Value** | `Monetary` | Median: `£662.57` | Cumulative lifetime gross completed spend (£); anchors customer value prioritization and Pareto revenue analysis. |
| **4. Order Economics** | `AvgBasketValue` | Median: `£289.56` | Mean spend per completed order (`Monetary / Frequency`); distinguishes high-ticket bulk buyers from frequent small-basket shoppers. |
| **5. Catalog Breadth** | `UniqueProducts` | Median: `35` SKUs | Count of distinct product stock codes purchased; measures cross-category stickiness vs. narrow single-SKU buying. |
| **6. Operational Friction** | `CancelRate` | Mean: `10.57%` *(Median: `0.00`)* | Proportion of cancelled invoices; directly isolates high-return/risky buyer cohorts that erode net margin. |

### 1.2 Multi-Dimensional Unsupervised Evaluation Criteria

Because customer clustering has no ground-truth labels, maximizing a single internal geometry metric—such as raw Silhouette score—often collapses meaningful commercial tiers into a trivial `K=2` split. Model selection and validation therefore rely on **five complementary criteria**:

* **Distributional Integrity:** Neutralizing heavy right-skewness and equalizing feature scales inside a Scikit-Learn `Pipeline` prior to distance calculations.
* **Centroid Protection:** Quarantining extreme wholesale outliers *before* K-Means fitting so core retail clusters remain interpretable.
* **Empirical Algorithm & Space Benchmarking:** Comparing Full 6D vs. PCA-reduced spaces, benchmarking `K-Means` against `GMM` and `AgglomerativeClustering`, and quantifying `AvgBasketValue` collinearity via ablation.
* **Partition Stability (ARI):** Auditing reproducibility across random seeds (**Multi-Seed ARI**) and data perturbations (**20× Bootstrap ARI**).
* **Boundary Honesty & Commercial Actionability:** Exposing borderline accounts (`margin < 0.15`) and verifying that every persona maps to a distinct CRM playbook.

---

## 🛡️ 2. Phase 1: Setup & Data Governance (Cells 1–4)

Strict transactional auditing and hygiene rules were enforced on all **541,909 raw UCI Online Retail ledger rows** (`ISO-8859-1` encoding, Dec 2010 – Dec 2011):

* **Raw Quality Audit (Cell 2):** Quantified **135,080 missing `CustomerID` rows (`24.93%` anonymous guest checkouts)**, **5,268 exact duplicates**, **9,288 cancelled rows (`C` prefix)**, **10,624 non-positive quantities**, **2,517 non-positive unit prices**, and **2,912 administrative non-product codes** (`POST`, `BANK CHARGES`, `AMAZONFEE`, `DOT`, `M`, etc.).
* **Behavioral Risk Extraction Before Filtering (Cell 3):** Rather than blindly deleting cancelled invoices, invoice-level `CancelCount` and `CancelRate` were engineered across **4,372 tracked customers** prior to filtering—revealing that **1,589 accounts (`36.34%`)** cancelled at least one invoice.
* **Structural Cleaning (Cell 4):** Filtering to valid completed product sales removed **150,756 noisy/untracked rows (`27.82%`)**, leaving **391,153 valid transactions**, **18,402 invoices**, **3,660 distinct SKUs**, and **4,334 unique customers** across **37 countries** (`£8,737,227.64` total gross completed revenue; **89.19% UK share**; `0` remaining nulls).

---

## 🔍 3. Phase 2: RFM+ Engineering, Skewness & PCA Diagnostics (Cells 5–8)

### 3.1 Aggregating RFM+ & Resolving the Scaling / Skewness Traps (Cells 5–7)

Using a snapshot reference date of `2011-12-10` (one day after the latest invoice), clean transactions were aggregated into the **4,334 × 6 `RFM+` table** (Cell 5). Raw statistics (Cell 6) proved both the **Scaling Trap** (`CancelRate` in `[0, 0.80]` vs. `Monetary` up to `£279,138.02`) and the **Skewness Trap** (`AvgBasketValue` skew = `41.46`, `Monetary` = `19.58`, `Frequency` = `11.95`).

Applying `FunctionTransformer(np.log1p)` followed by `StandardScaler()` (Cell 7, `images/skewness_before_after_log1p.png`) symmetrized the distributions dramatically—dropping **`AvgBasketValue` skewness from `41.46` to `0.28`**, `Monetary` from `19.58` to `0.40`, `Frequency` from `11.95` to `1.21`, and `UniqueProducts` from `6.92` to `-0.24`.

### 3.2 Correlation, PCA Loadings & Reconstruction Check (Cell 8)

Correlation and PCA diagnostics (`images/correlation_and_pca_variance.png`) showed expected positive coupling between `Monetary` and `Frequency` (`r = 0.81`) and `UniqueProducts` (`r = 0.69`), while `Recency` correlates negatively with `Frequency` (`r = -0.57`):

* **Latent Axes:** **PC1 (`52.76%`)** captures *Overall Customer Value & Activity*, **PC2 (`18.12%`)** captures *Bulk/Infrequent & Risky Orders* (`70.88%` cumulative in 2D), and **PC3 (`14.40%`)** isolates *Cancellation Behavior* (`85.29%` cumulative in 3D).
* **Reconstruction Fidelity & Near-Collinearity:** Total 2D PCA reconstruction error per customer (`1.7470`) matched the sum of discarded component variances (`1.7474`), while **PC6 carried only `0.05%` variance** due to the log-space identity $\log(\text{AvgBasketValue}) \approx \log(\text{Monetary}) - \log(\text{Frequency})$. PCA is used strictly for 2D visualization; final modeling runs in the full 6D scaled space.

---

## 🚨 4. Phase 3: Multi-Method Anomaly Detection & Wholesale Quarantine (Cells 9–12)

Before clustering regular retail buyers, four distinct anomaly detectors were evaluated side by side (Cells 9–11):

| Stage-1 Anomaly Detector | Flagged Count | Flagged % | Median Monetary (£) | Revenue Share (%) |
| :--- | :---: | :---: | :---: | :---: |
| **K-Means Distance (`Mean + 3*Std`)** | `65` | `1.50%` | £9,341.26 | `28.77%` |
| **PCA Recon Error (`Mean + 3*Std`)** | `68` | `1.57%` | £3,083.21 | `16.57%` |
| **Isolation Forest (`contamination=0.02`, Selected)** | **`87`** | **`2.01%`** | **£18,641.01** | **`35.29%`** |
| **Local Outlier Factor (`LOF`, `k=20`, `2%`)** | `87` | `2.01%` | £437.02 | `10.10%` |

* **Contamination Sensitivity Sweep (Cell 10):** Testing `1.0%–5.0%` rates anchored near Cell 9's ~1.5% statistical cutoffs confirmed `contamination = 0.02` as a reasonable, pragmatic operational threshold—capturing **87 accounts (`2.01%`)** generating **35.29% (`£3.08M`)** of total revenue (`69.0%` confirmed by at least one other detector; `10` unanimous across all four methods).
* **Quarantine Composition (Cells 11–12):** Rather than dropping outliers, the 87 accounts were quarantined into **`VIP Wholesale / Anomalies`** (`63` high-value whales above the P95 cutoff of `£5,735.22` accounting for `34.81%` of total revenue + `24` lower-spend behavioral edge cases), leaving **4,247 regular retail customers** (`rfm_regular`) for Stage-2 clustering (`images/anomaly_detection_pca.png`).

---

## ⚙️ 5. Phase 4: Stage-2 Clustering, Benchmarking & Stability Validation (Cells 13–16)

### 5.1 Optimal `K` Selection & Feature Space Comparison (Cells 13–14)

Sweeping `K = 2..8` on `rfm_regular` (`images/kmeans_elbow_and_silhouette.png`) identified **`K = 4`** at the sharpest relative Elbow bend (**16.74%** inertia drop from `13,817.02 → 11,504.07`, flattening to `10.71%` at `K = 5`) with **6D Silhouette = `0.2529`**. Comparing clustering pipelines fairly in the original 6D space confirmed that **Full 6D Scaled K-Means (`0.2529`)** outperformed `PCA-3D` (`0.2523`) and `PCA-2D` (`0.2111`, which loses the cancellation axis).

### 5.2 Empirical Stage-2 Algorithm Benchmark (Cell 14)

To ensure `K-Means` was chosen on empirical evidence rather than default convention, we benchmarked three clustering families in the identical 6D scaled space (`K = 4`):

| Stage-2 Algorithm (`6D Scaled, K=4`) | Silhouette (↑) | Davies-Bouldin (↓) | Calinski-Harabasz (↑) | ARI vs. K-Means |
| :--- | :---: | :---: | :---: | :---: |
| **K-Means (`K=4`, Selected)** | **`0.2529`** | `1.2722` | **`1,718.5`** | `1.0000` |
| **Agglomerative Clustering (`Ward`)** | `0.2341` | **`1.2636`** | `1,516.4` | `0.5809` |
| **Gaussian Mixture Model (`GMM`, Full)** | `0.1865` | `1.5596` | `1,199.5` | `0.3917` |

`K-Means` delivered the strongest overall Silhouette cohesion (`0.2529`) and variance-ratio separation (`CH = 1,718.5`) while supporting fast, deterministic real-time `transform()` distance auditing for new customers (whereas `Agglomerative` lacks native out-of-sample `predict()`, and `GMM` degraded cohesion to `0.1865`, with `0.28%` soft-assignment uncertainty below `0.75` probability).

### 5.3 Collinearity Ablation Test: 6D vs. 5D (`AvgBasketValue`) (Cell 14)

Because `PC6 = 0.05%` reflects $\log(\text{AvgBasketValue}) \approx \log(\text{Monetary}) - \log(\text{Frequency})$, retaining all three columns assigns higher effective Euclidean weight to order-value economics relative to `Recency` and `CancelRate`. Running an explicit ablation dropping `AvgBasketValue` quantified this design choice:

* **6D (with `AvgBasketValue`):** `Silhouette = 0.2529` | `Davies-Bouldin = 1.2722` | `Calinski-Harabasz = 1,718.5`
* **5D (without `AvgBasketValue`):** `Silhouette = 0.2839` | `Davies-Bouldin = 1.1597` | `Calinski-Harabasz = 2,216.5`
* **Partition Agreement (`ARI 6D vs. 5D`):** **`0.6351`** — confirming moderate structural sensitivity where retaining `AvgBasketValue` intentionally differentiates bulk-basket vs. small-basket shoppers for CRM actionability.

### 5.4 Multi-Seed & Bootstrap Stability + Representative Customers (Cells 15–16)

| Validation Protocol | Evaluation Design | Result | Analytical Interpretation |
| :--- | :--- | :---: | :--- |
| **Multi-Seed Stability** | 5 independent random seeds (`0, 13, 42, 99, 2024`) | **Mean ARI = `0.9967`** | Near-identical partitions (`Inertia`: `11,504.04–11,504.12`, `Silhouette`: `0.2528–0.2529`). |
| **Bootstrap Resampling** | 20 resampled iterations | **Mean ARI = `0.9349`** *(Min: `0.8702`)* | High structural resilience to sampling perturbations across the retail base. |
| **Centroid Representatives** | `np.argmin` Euclidean distance per cluster | 4 real UCI anchors | Customers `14334`, `13034`, `17462`, and `15663` cleanly exemplify the 4 retail personas (`images/customer_clusters_pca.png`). |

---

## 🏆 6. Phase 5: Personas, Boundary Audit, Limitations & Production (Cells 17–20)

### 6.1 Seed-Invariant Personas & Pareto Revenue Concentration (Cell 17)

Because K-Means integer IDs permute arbitrarily across runs, `build_persona_map()` inspects fitted centroid statistics dynamically and binds every cluster deterministically to its business persona. Reuniting all **4,334 customers** exposes sharp **Pareto concentration** (`images/persona_profiles_and_pareto.png`): **`27.85%`** of buyers (*VIP Wholesale* + *Loyal Champions*) generate **`78.24%` (`£6.84M`)** of verified revenue:

| Persona Segment | Share of Buyers | Share of Revenue | Median Spend | Median Orders | Mean Cancel Rate | Recommended Commercial Action |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **💎 VIP Wholesale / Anomalies** | `2.01%` (87) | **`35.29%`** (£3.08M) | £18,641 | 27 | `25%` | Dedicated B2B account managers, tiered wholesale contracts, and manual audit of low-spend/reversal edge cases. |
| **🏆 Loyal Champions** | `25.84%` (1,120) | **`42.95%`** (£3.75M) | £2,534 | 7 | `14%` | VIP loyalty perks and early seasonal catalog drops; avoid heavy discounting to protect margins. |
| **⚡ Steady Core Shoppers** | `32.26%` (1,398) | `12.26%` (£1.07M) | £600 | 2 | `0%` | Personalized cross-sell bundles and free-shipping thresholds to upgrade into Loyal Champions. |
| **⚠️ High-Return / Risky Buyers** | `16.27%` (705) | `7.18%` (£627K) | £700 | 2 | **`39%`** | Audit top-cancelled SKUs, refine product specs/packaging, and reduce return policy friction. |
| **🌙 Hibernating / Low-Value** | `23.63%` (1,024) | `2.33%` (£204K) | £177 | 1 | `1%` | Low-cost automated email reactivation flows; suppress expensive paid retargeting campaigns. |

### 6.2 Boundary Separation Audit & Honest Methodological Limitations (Cell 18)

Auditing Euclidean centroid separation margins (`d_2 - d_1`) via `final_kmeans_pipeline.transform()` revealed a healthy median margin of **`0.9964`**, while **`348` customers (`8.19%`)** sit within tight transition zones (`Margin < 0.15`, mainly `Hibernating <-> Steady Core` [172] and `Loyal Champions <-> Steady Core` [86]). Both the notebook and web app surface `Boundary_Margin`, `RunnerUp_Segment`, and `Is_Borderline` transparently.

Key methodological limitations documented explicitly:
* **Gross Completed Spend vs. Full Order Reversals (`CustomerID 12346` & `16446`):** In Cell 4, `C`-prefixed cancellations were separated to engineer `CancelRate` without netting matched credit notes against original invoices. Consequently, `Monetary` measures **Gross Completed Spend** rather than Net Revenue. Famous UCI full-reversal accounts—notably **`CustomerID 12346`** (`£77,183.60`, `CancelRate = 0.50`) and **`16446`** (`£168,472.50`, `CancelRate = 0.33`)—remain quarantined in Stage 1 (`VIP Wholesale / Anomalies`); production ERP pipelines should reconcile credit notes upstream prior to revenue aggregation.
* **Collinearity Weighting (`AvgBasketValue`):** Retaining `AvgBasketValue` alongside `Monetary` and `Frequency` intentionally emphasizes basket economics in Euclidean distance (`6D vs. 5D ARI = 0.6351`).
* **Mixed Stage-1 Anomaly Composition:** Beyond the `63` high-value wholesalers (`>= £5,735.22`), `24` flagged accounts are lower-spend behavioral edge cases requiring operational review rather than VIP perks.
* **Natural Overlap, Guest Traffic & Geographic/Temporal Scope:** `Silhouette = 0.2529` reflects continuous real-world shopping behavior; `24.93%` of raw rows lacked `CustomerID`; `89.19%` of transactions occurred in the UK during 2010–2011; and unsupervised segments are descriptive rather than causal (requiring A/B tests to prove campaign lift).

### 6.3 Pipeline Serialization, Embedded Metadata & Guardrails (Cells 19–20)

* **Compact Self-Contained Bundle (Cell 19):** `iso_pipeline`, `final_kmeans_pipeline`, `PERSONA_MAP`, `FEATURE_COLS`, **`store_benchmark`**, and **`p95_monetary` (`£5,735.22`)** are serialized together into `models/customer_segmentation_pipeline.joblib` (`joblib.dump(..., compress=3)`), yielding **`337.2 KB`** (`0.3293 MB`), verified via `np.allclose(..., True)`.
* **Cryptographic & Schema Security:** Runtime startup computes a live **`SHA-256`** checksum (`bc3ee87eb9a593f09fdee5f39d7725ee...`), enforces exact column order via `feature_names_in_`, and blocks Out-of-Distribution (OOD) records (`Recency < 0`, `Frequency < 1`, `Monetary <= 0`, `AvgBasketValue <= 0`, `UniqueProducts < 1`, or `CancelRate` outside `[0, 1]`).
* **Deterministic Dependencies (Cell 20):** Auto-generated locked `requirements.txt` (`==`) preventing cross-environment deserialization drift.

---

## 🖥️ 7. Interactive Decision-Support Suite (`Retail Pulse` Web Application)

The serialized bundle powers a 4-page **Streamlit + Plotly** analytics application (`app/app.py`) styled in a dark **Bento Grid** architecture with zero hardcoded benchmarks (reading `store_benchmark` and `p95_monetary` directly from the `.joblib` artifact):

1. **Single Customer Predictor:** Real-time two-stage inference with 5 one-click UCI presets, benchmark delta pills against the **UCI Store Baseline**, interactive **Plotly Radar Fingerprint**, 6D **Centroid Distance Chart**, and a **Vectorized Batch What-If Simulator** computing exact order or cancellation-rate targets needed for segment upgrades in a single model pass.
2. **Batch Segmentation Dashboard:** CSV upload supporting both numeric and alphanumeric enterprise `CustomerID`s (e.g., `CUST-1042`) plus a 15-customer UCI demo batch, persistent OOD row blocking alerts, executive KPI strip, animated gradient `Segment Performance` bars, interactive log-scale `Orders vs. Spend` scatter and `Pareto` curves, inline progress-bar ledger, and one-click **Enriched CSV Export**.
3. **Customer Explorer (Row-by-Row):** Persona filtering and account drill-down with dual benchmarking (uploaded **Batch Baseline** + **UCI Store Baseline**), radar profiling, boundary separation audit, and tailored action playbooks.
4. **User Guide & Model Specifications:** Benchmark persona table, verified ARI & algorithm comparison cards, honest limitations documentation, and live `SHA-256` artifact integrity display.