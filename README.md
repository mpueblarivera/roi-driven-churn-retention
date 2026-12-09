# ROI-Driven Churn Retention: Predictive Modeling, Archetypes & EVaR Optimization

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.7+-9cf)](pyproject.toml)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-FF6F00)](src/modeling.py)
[![uv](https://img.shields.io/badge/uv-managed-DE5FE9?logo=astral&logoColor=white)](uv.lock)

End-to-end **Data Science & Decision-Optimization** pipeline for telecom subscriber retention. Instead of deploying blanket retention discounts that erode ARPU and subsidize *Sure Things*, this project combines **gradient-boosted churn modeling (`LightGBM`)**, **unsupervised behavioral archetypes (`K-Means`)**, **log-odds prior recalibration**, and **6-month Expected Margin at Risk (EVaR)** ranking to allocate retention budget where it maximizes net margin.

> **Branch note:** This `main` branch showcases the primary retention & economics project cleanly. Additional exploratory coursework subprojects are preserved in the `dev` branch.

---

## 1. Executive Summary & Economic Impact

Evaluated on a stratified holdout test cohort ($n = 20{,}000$, recalibrated from a 49.56% case-control sample to a 15.0% real-world 6-month churn prior at 70% gross margin):

| Retention Policy (Top 10% EVaR) | Program Cost | Retained Margin | 6M Net Margin | Projected ROI | Break-Even Lift |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **3-Tier EVaR Playbook (Recommended)** | **$12.8K** | **$42.0K** | **+$29.2K** | **+228%** | **4.9%** |
| Flat $35 Retention Voucher (Baseline) | $70.0K | $47.5K | -$22.5K | -32% | 26.4% |

- **Downside resilience:** The 3-tier policy remains profitable (**+99% ROI**) even under pessimistic take-up/uplift assumptions.
- **Revenue asymmetry:** Top-quartile subscribers (Q4) generate **48.4% of total revenue** ($113/mo vs. $24/mo in Q1; 4.7x ratio), explaining why flat vouchers destroy value on low-ARPU segments.
- **Silent churn detection:** **55.7%** of subscribers never contact customer care yet exhibit the highest churn rate (**51.8%** vs. 44.1% for frequent callers), making proactive ML scoring essential.

![Scenario and Sensitivity ROI Comparison](docs/figures/phase41_tiered_roi_comparison.png)

---

## 2. Exploratory Diagnostics & Commercial Levers (`src/data_prep.py`)

- **Data Audit & Leakage-Free Feature Engineering:** Exact 1:1 join across `Client.csv` (50 cols) and `Record.csv` (51 cols) for **100,000 subscribers** ($5.85M/month revenue). Preserves informative operational missingness as explicit flags (missing `change_mou` correlates with **76.1% churn**; missing `rev_Mean` with **68.6% churn**) and engineers 11 domain features (`overage_share`, `mrc_share`, `inactive_subs`, `eqp_to_tenure_ratio`, `drop_blk_rate`, `mou_trend_3v6`, `rev_per_mou`).

![Informative Missingness](docs/figures/eda_missingness_informativa.png)

![Revenue Asymmetry Pareto](docs/figures/eda_bloque_a_pareto.png)

![Silent Churn](docs/figures/eda_bloque_b_silent_churn.png)

![Actionable Retention Levers](docs/figures/eda_bloque_c_levers.png)

---

## 3. Unsupervised Archetypes & Predictive Modeling (`src/archetypes.py`, `src/modeling.py`)

### Behavioral Segmentation (`K-Means`, $K=5$)
Fitted **strictly without the target (`churn`)** on 9 standardized billing, usage, handset, and household features, isolating *Household Contagion* (56.0% churn), *Aging Handset* (54.0%), and *Overage-Shocked* (53.1% churn, 59.2% in Q4).

![Customer Archetypes Matrix](docs/figures/phase31_archetypes_matrix.png)

### Model Benchmarking, Calibration & SHAP Explainability
Stratified 80/20 train/test split ($n_{\text{test}} = 20{,}000$) + 5-fold stratified CV, followed by log-odds prior recalibration ($49.56\% \rightarrow 15.0\%$).

| Model | 5-Fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Precision@10% |
| :--- | ---: | ---: | ---: | ---: |
| **LGBMClassifier (Champion)** | **0.6965** | **0.6955** | **0.6845** | **79.4%** |
| XGBClassifier | 0.6950 | 0.6948 | 0.6839 | 79.2% |
| LogisticRegression (Baseline) | 0.6379 | 0.6413 | 0.6244 | 70.2% |

- **Calibration & Lift:** Brier Score = **0.2205**; targeting the **Top 10% EVaR** captures **28.1%** of total lost revenue.
- **SHAP Drivers (`TreeExplainer`, $n = 2{,}000$ holdout):** `eqpdays` (mean $|\text{SHAP}| = 0.212, r=+0.68$), `change_mou` ($0.145, r=-0.61$), `rev_per_mou` ($0.091$), `hnd_price` ($0.076$), and `totmrc_Mean` ($0.065$).

| Model Lift & Revenue Capture | SHAP Actionable Drivers |
| :---: | :---: |
| ![Model Lift](docs/figures/phase32_model_lift.png) | ![SHAP Drivers](docs/figures/phase32_shap_drivers.png) |

---

## 4. 3-Tier Commercial Playbook & Causal Validation (`src/economics.py`)

| Tier | Eligibility Rule | Intervention Lever | Unit Cost |
| :--- | :--- | :--- | :--- |
| **Tier 2: Zero-Subsidy** | `overage_share >= 25%` or `inactive_subs >= 1` | Plan right-sizing or family consolidation | $2 CRM ($0 disc.) |
| **Tier 1: High-Touch** | Q3–Q4 spend & (`eqpdays >= 365` or top-quartile risk) | Concierge outreach + handset upgrade | $25 |
| **Tier 3: Low-Cost Digital** | Q1 and remaining preventive cohort | Automated SMS / in-app retention nudge | $3 |

![3-Tier Allocation Breakdown](docs/figures/phase41_tier_allocation_breakdown.png)

**Causal A/B Pilot Design (Go/No-Go before full rollout):**
- **Design:** 6-month stratified randomized pilot ($n = 10{,}000$: 5,000 Treatment vs. 5,000 Control) stratified by tier, spend quartile, and risk decile.
- **Statistical Power:** $>85\%$ power ($\alpha = 0.05$) to detect a $\ge 2.0\text{ pp}$ churn reduction.
- **Decision Rule:** Scale if measured causal uplift exceeds the **4.9% break-even threshold** ($p < 0.05$) without ARPU or care-volume guardrail degradation.

---

## 5. Repository Structure

```text
.
├── src/
│   ├── data_prep.py        # 1:1 join, audit, leakage-free feature engineering
│   ├── archetypes.py       # Unsupervised K-Means (K=5) behavioral segmentation
│   ├── modeling.py         # LightGBM/XGBoost/LogReg CV benchmarking & SHAP
│   └── economics.py        # Log-odds recalibration, EVaR ranking & 3-tier ROI simulation
├── docs/
│   └── figures/            # High-resolution EDA, model lift, SHAP & ROI charts
├── notebooks/
│   └── MartinPuebla.ipynb  # Full reproducible analysis & visualization notebook
├── slides/
│   ├── main.tex            # Executive Beamer deck source
│   └── MartinPuebla.pdf    # Compiled 15-slide executive presentation
├── pyproject.toml          # PEP 621 project metadata & dependencies
└── uv.lock                 # Deterministic dependency lockfile
```

---

## 6. Reproducibility & Setup

This repository uses **Python 3.11+** and **`uv`** for deterministic environment management.

```bash
# 1. Clone and sync dependencies
git clone https://github.com/mpueblarivera/roi-driven-churn-retention.git
cd roi-driven-churn-retention
uv sync

# 2. Launch the analysis notebook
uv run jupyter lab notebooks/MartinPuebla.ipynb
```

> **Dataset & Reproducibility Note:** This project uses the 100,000-subscriber US wireless telecom churn dataset ([Cell2Cell / Telecom Customer Churn on Kaggle](https://www.kaggle.com/datasets/abhinav89/telecom-customer)), provided in the GCI World 2026 program split into `Client.csv` (50 cols) and `Record.csv` (51 cols). Raw CSV files are excluded via `.gitignore`; place `Client.csv` and `Record.csv` inside `data/raw/` to re-execute the pipeline end-to-end.
