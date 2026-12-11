# ROI-Driven Churn Retention: Predictive Modeling, Archetypes & EVaR Optimization

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.7+-9cf?style=for-the-badge)](pyproject.toml)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-FF6F00?style=for-the-badge)](src/modeling.py)
[![uv](https://img.shields.io/badge/uv-managed-DE5FE9?style=for-the-badge&logo=astral&logoColor=white)](uv.lock)

Data science and decision-optimization pipeline for telecom subscriber retention. The project combines `LightGBM` churn modeling, unsupervised `K-Means` behavioral archetypes, log-odds prior recalibration, and 6-month Expected Margin at Risk (EVaR) ranking to allocate retention budget where it maximizes net margin.

> Branch note: `main` contains only the primary retention project. Additional exploratory coursework subprojects remain in `dev`.

## 1. Executive Summary & Economic Impact

Results below come from a stratified holdout test cohort ($n = 20{,}000$), recalibrated from a 49.56% case-control sample to a 15.0% real-world 6-month churn prior at 70% gross margin:

| Retention Policy (Top 10% EVaR) | Program Cost | Retained Margin | 6M Net Margin | Projected ROI | Break-Even Lift |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 3-Tier EVaR Playbook (Recommended) | $12.8K | $42.0K | +$29.2K | +228% | 4.9% |
| Flat $35 Retention Voucher (Baseline) | $70.0K | $47.5K | -$22.5K | -32% | 26.4% |

Three findings drive this policy:
- The 3-tier allocation stays profitable (+99% ROI) even under pessimistic take-up and uplift assumptions.
- Top-quartile subscribers (Q4) generate 48.4% of total revenue ($113/mo vs. $24/mo in Q1, a 4.7x gap), so flat vouchers lose money on low-ARPU segments.
- 55.7% of subscribers never call customer care yet show the highest churn rate (51.8% vs. 44.1% among frequent callers). Reactive retention misses them, which requires proactive ML scoring.

![Scenario and Sensitivity ROI Comparison](docs/figures/phase41_tiered_roi_comparison.png)

## 2. Exploratory Diagnostics & Commercial Levers (`src/data_prep.py`)

`src/data_prep.py` performs an exact 1:1 join across `Client.csv` (50 columns) and `Record.csv` (51 columns) for 100,000 subscribers ($5.85M/month total revenue). It keeps operational missingness as explicit flags (missing `change_mou` correlates with 76.1% churn; missing `rev_Mean` with 68.6% churn) and builds 11 leakage-free domain features (`overage_share`, `mrc_share`, `inactive_subs`, `eqp_to_tenure_ratio`, `drop_blk_rate`, `mou_trend_3v6`, `rev_per_mou`).

![Informative Missingness](docs/figures/eda_missingness_informativa.png)

![Revenue Asymmetry Pareto](docs/figures/eda_bloque_a_pareto.png)

![Silent Churn](docs/figures/eda_bloque_b_silent_churn.png)

![Actionable Retention Levers](docs/figures/eda_bloque_c_levers.png)

## 3. Unsupervised Archetypes & Predictive Modeling (`src/archetypes.py`, `src/modeling.py`)

### Behavioral Segmentation (`K-Means`, $K=5$)

`K-Means` is fitted without the target (`churn`) on 9 standardized billing, usage, handset, and household features. The clusters separate Household Contagion (56.0% churn), Aging Handset (54.0%), and Overage-Shocked (53.1% churn, with 59.2% of that group in Q4).

![Customer Archetypes Matrix](docs/figures/phase31_archetypes_matrix.png)

### Model Benchmarking, Calibration & SHAP Explainability

Models are evaluated on a stratified 80/20 split ($n_{\text{test}} = 20{,}000$) with 5-fold stratified CV, followed by log-odds prior recalibration ($49.56\% \rightarrow 15.0\%$).

| Model | 5-Fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Precision@10% |
| :--- | ---: | ---: | ---: | ---: |
| LGBMClassifier (Champion) | 0.6965 | 0.6955 | 0.6845 | 79.4% |
| XGBClassifier | 0.6950 | 0.6948 | 0.6839 | 79.2% |
| LogisticRegression (Baseline) | 0.6379 | 0.6413 | 0.6244 | 70.2% |

The champion `LGBMClassifier` reaches a Brier Score of 0.2205 and captures 28.1% of lost revenue inside the Top 10% EVaR decile. On a 2,000-customer holdout sample (`TreeExplainer`), the top actionable drivers by mean $|\text{SHAP}|$ are `eqpdays` (0.212, $r=+0.68$), `change_mou` (0.145, $r=-0.61$), `rev_per_mou` (0.091), `hnd_price` (0.076), and `totmrc_Mean` (0.065).

| Model Lift & Revenue Capture | SHAP Actionable Drivers |
| :---: | :---: |
| ![Model Lift](docs/figures/phase32_model_lift.png) | ![SHAP Drivers](docs/figures/phase32_shap_drivers.png) |

## 4. 3-Tier Commercial Playbook & Causal Validation (`src/economics.py`)

| Tier | Eligibility Rule | Intervention Lever | Unit Cost |
| :--- | :--- | :--- | :--- |
| Tier 2: Zero-Subsidy | `overage_share >= 25%` or `inactive_subs >= 1` | Plan right-sizing or family consolidation | $2 CRM ($0 disc.) |
| Tier 1: High-Touch | Q3-Q4 spend & (`eqpdays >= 365` or top-quartile risk) | Concierge outreach + handset upgrade | $25 |
| Tier 3: Low-Cost Digital | Q1 and remaining preventive cohort | Automated SMS / in-app retention nudge | $3 |

![3-Tier Allocation Breakdown](docs/figures/phase41_tier_allocation_breakdown.png)

Before full rollout, `src/economics.py` specifies a 6-month stratified randomized A/B pilot ($n = 10{,}000$: 5,000 Treatment vs. 5,000 Control, stratified by tier, spend quartile, and risk decile). The design has >85% statistical power ($\alpha = 0.05$) to detect a $\ge 2.0\text{ pp}$ churn drop. The Go/No-Go rule scales only if measured causal uplift beats the 4.9% break-even threshold ($p < 0.05$) with no ARPU or care-volume degradation.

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

## 6. Reproducibility & Setup

This repository uses Python 3.11+ and `uv`.

```bash
# 1. Clone and sync dependencies
git clone https://github.com/mpueblarivera/roi-driven-churn-retention.git
cd roi-driven-churn-retention
uv sync

# 2. Launch the analysis notebook
uv run jupyter lab notebooks/MartinPuebla.ipynb
```

> Dataset note: This project uses the 100,000-subscriber US wireless telecom churn dataset ([Cell2Cell / Telecom Customer Churn on Kaggle](https://www.kaggle.com/datasets/abhinav89/telecom-customer)), provided in the GCI World 2026 program split into `Client.csv` (50 cols) and `Record.csv` (51 cols). Raw CSV files are excluded via `.gitignore`; place both files in `data/raw/` to re-run the pipeline.
