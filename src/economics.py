"""Tiered ROI-Driven Retention economic simulation and sensitivity analysis
for the GCI Telecom Retention project (Phase 4.1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd


DEFAULT_SCENARIO_EFFECTIVENESS: dict[str, dict[str, float]] = {
    "pesimista": {
        "Tier 1: Alto Toque": 0.14,
        "Tier 2: Costo-Cero": 0.09,
        "Tier 3: Bajo Costo Digital": 0.04,
        "Baseline Voucher Uniforme": 0.11,
    },
    "base": {
        "Tier 1: Alto Toque": 0.22,
        "Tier 2: Costo-Cero": 0.15,
        "Tier 3: Bajo Costo Digital": 0.08,
        "Baseline Voucher Uniforme": 0.18,
    },
    "optimista": {
        "Tier 1: Alto Toque": 0.30,
        "Tier 2: Costo-Cero": 0.21,
        "Tier 3: Bajo Costo Digital": 0.12,
        "Baseline Voucher Uniforme": 0.25,
    },
}


@dataclass(frozen=True)
class EconomicAssumptions:
    """Explicit business, calibration, and cost assumptions for 6-month ROI simulation."""

    horizon_months: int = 6
    gross_margin: float = 0.70
    sample_churn_prior: float = 0.49562
    real_churn_prior_6m: float = 0.15
    high_eqpdays_threshold: float = 365.0
    high_risk_quantile: float = 0.75
    overage_threshold: float = 0.25
    inactive_subs_threshold: float = 1.0
    cost_alto_toque: float = 25.0
    cost_costo_cero: float = 2.0
    cost_digital: float = 3.0
    cost_uniform_voucher: float = 35.0
    scenario_effectiveness: dict[str, dict[str, float]] = field(
        default_factory=lambda: {
            k: dict(v) for k, v in DEFAULT_SCENARIO_EFFECTIVENESS.items()
        }
    )

    def tier_cost_map(self) -> dict[str, float]:
        """Return unit intervention cost ($) per tier."""
        return {
            "Tier 1: Alto Toque": self.cost_alto_toque,
            "Tier 2: Costo-Cero": self.cost_costo_cero,
            "Tier 3: Bajo Costo Digital": self.cost_digital,
        }

    def to_dataframe(self) -> pd.DataFrame:
        """Export explicit assumptions as a clean summary DataFrame."""
        rows = [
            ("Horizonte de evaluación", f"{self.horizon_months} meses", "Ventana estándar de retención post-intervención"),
            ("Margen bruto telecom", f"{self.gross_margin:.0%}", "Margen operativo sobre ingreso mensual (rev_Mean)"),
            ("Prior muestral (dataset)", f"{self.sample_churn_prior:.2%}", "Balance 50/50 case-control en base de entrenamiento"),
            ("Prior real 6 meses", f"{self.real_churn_prior_6m:.1%}", "Tasa base acumulada (~2.7% churn mensual) vía offset log-odds"),
            ("Costo Tier 1 (Alto Toque)", f"${self.cost_alto_toque:,.2f}", "Concierge + subsidio/upgrade focalizado en Q3-Q4"),
            ("Costo Tier 2 (Costo-Cero)", f"${self.cost_costo_cero:,.2f}", "Right-Sizing / Plan Familiar ($0 incentivo + $2 CRM)"),
            ("Costo Tier 3 (Bajo Costo Digital)", f"${self.cost_digital:,.2f}", "Campaña automatizada SMS / App push en Q1 y base"),
            ("Costo Baseline (Voucher Uniforme)", f"${self.cost_uniform_voucher:,.2f}", "Incentivo plano aplicado sin diferenciación por tier"),
            ("Efectividad Base (T1 / T2 / T3 / Base)", "22% / 15% / 8% / 18%", "Reducción relativa de probabilidad de churn a 6 meses"),
        ]
        return pd.DataFrame(rows, columns=["Supuesto", "Valor", "Justificación"])


def recalibrate_probabilities(
    probs: np.ndarray | pd.Series,
    sample_prior: float = 0.49562,
    real_prior: float = 0.15,
) -> np.ndarray:
    """Recalibrate case-control model probabilities to a real-world prior via log-odds offset."""
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    logit_p = np.log(p / (1.0 - p))
    offset = np.log((real_prior / (1.0 - real_prior)) / (sample_prior / (1.0 - sample_prior)))
    calibrated_logit = logit_p + offset
    return 1.0 / (1.0 + np.exp(-calibrated_logit))


def prepare_test_economics_df(
    df_full: pd.DataFrame,
    test_predictions: pd.DataFrame,
    model_name: str,
    assumptions: EconomicAssumptions = EconomicAssumptions(),
) -> pd.DataFrame:
    """Join test set predictions with customer features and compute 6-month EVaR."""
    prob_col = f"prob_{model_name}"
    if prob_col not in test_predictions.columns:
        raise ValueError(f"Expected column '{prob_col}' in test_predictions.")

    needed_cols = [
        c
        for c in (
            "rev_Mean",
            "rev_quartile",
            "eqpdays",
            "overage_share",
            "inactive_subs",
            "custcare_Mean",
            "change_mou",
            "archetype",
        )
        if c in df_full.columns
    ]

    merged = df_full.loc[test_predictions.index, needed_cols].copy()
    merged["y_true"] = test_predictions["y_true"].to_numpy()
    merged["prob_raw"] = test_predictions[prob_col].to_numpy()

    if "rev_quartile" not in merged.columns:
        merged["rev_quartile"] = pd.qcut(
            merged["rev_Mean"],
            q=4,
            labels=["Q1", "Q2", "Q3", "Q4"],
            duplicates="drop",
        )

    merged["rev_Mean"] = merged["rev_Mean"].fillna(merged["rev_Mean"].median()).clip(lower=0.0)
    merged["eqpdays"] = merged["eqpdays"].fillna(0.0).clip(lower=0.0)
    merged["overage_share"] = merged["overage_share"].fillna(0.0).clip(lower=0.0)
    merged["inactive_subs"] = merged["inactive_subs"].fillna(0.0).clip(lower=0.0)

    merged["prob_cal_6m"] = recalibrate_probabilities(
        merged["prob_raw"],
        sample_prior=assumptions.sample_churn_prior,
        real_prior=assumptions.real_churn_prior_6m,
    )
    merged["margin_6m"] = merged["rev_Mean"] * assumptions.horizon_months * assumptions.gross_margin
    merged["evar_6m"] = merged["prob_cal_6m"] * merged["margin_6m"]
    merged["evar_raw"] = merged["prob_raw"] * merged["rev_Mean"]
    return merged


def assign_retention_tiers(
    test_df: pd.DataFrame,
    assumptions: EconomicAssumptions = EconomicAssumptions(),
) -> pd.DataFrame:
    """Assign each test customer to a ROI-driven retention tier and operational lever."""
    out = test_df.copy()
    high_risk_cutoff = float(out["prob_cal_6m"].quantile(assumptions.high_risk_quantile))

    is_overage = out["overage_share"] >= assumptions.overage_threshold
    is_household = out["inactive_subs"] >= assumptions.inactive_subs_threshold
    is_costo_cero = is_overage | is_household

    is_q3_q4 = out["rev_quartile"].astype(str).isin(["Q3", "Q4"])
    is_aging_or_high_risk = (out["eqpdays"] >= assumptions.high_eqpdays_threshold) | (
        out["prob_cal_6m"] >= high_risk_cutoff
    )
    is_alto_toque = (~is_costo_cero) & is_q3_q4 & is_aging_or_high_risk
    is_q1 = out["rev_quartile"].astype(str) == "Q1"

    out["tier"] = np.where(
        is_costo_cero,
        "Tier 2: Costo-Cero",
        np.where(
            is_alto_toque,
            "Tier 1: Alto Toque",
            "Tier 3: Bajo Costo Digital",
        ),
    )

    out["palanca"] = np.select(
        [
            is_overage,
            (~is_overage) & is_household,
            is_alto_toque & (out["eqpdays"] >= assumptions.high_eqpdays_threshold),
            is_alto_toque,
            is_q1,
        ],
        [
            "Right-Sizing (Overage >=25%)",
            "Plan Familiar (Reactivación)",
            "Concierge + Upgrade Equipo",
            "Concierge Retención Q3-Q4",
            "Nudge Digital Q1 (SMS/App)",
        ],
        default="CRM Digital Preventivo",
    )

    cost_map = assumptions.tier_cost_map()
    out["unit_cost_tiered"] = out["tier"].map(cost_map).astype(float)
    out["unit_cost_uniform"] = float(assumptions.cost_uniform_voucher)
    return out


def _evaluate_cohort(
    cohort: pd.DataFrame,
    strategy: str,
    scenario: str,
    top_frac: float,
    assumptions: EconomicAssumptions,
) -> dict[str, float | int | str]:
    """Compute economic KPIs for a targeted cohort under Tiered or Uniform strategy."""
    eff_map = assumptions.scenario_effectiveness[scenario]
    evar_total = float(cohort["evar_6m"].sum())

    if strategy == "Tiered Retention":
        costs = cohort["unit_cost_tiered"].to_numpy(dtype=float)
        effs = cohort["tier"].map(eff_map).to_numpy(dtype=float)
    else:
        costs = cohort["unit_cost_uniform"].to_numpy(dtype=float)
        effs = np.full(len(cohort), eff_map["Baseline Voucher Uniforme"], dtype=float)

    retained_values = cohort["evar_6m"].to_numpy(dtype=float) * effs
    total_cost = float(costs.sum())
    retained_total = float(retained_values.sum())
    net_benefit = retained_total - total_cost
    roi_pct = (net_benefit / total_cost * 100.0) if total_cost > 0 else 0.0
    break_even_pct = (total_cost / evar_total * 100.0) if evar_total > 0 else 0.0
    avg_eff_pct = (retained_total / evar_total * 100.0) if evar_total > 0 else 0.0

    return {
        "scenario": scenario,
        "top_pct": f"Top {int(round(top_frac * 100))}%",
        "top_frac": float(top_frac),
        "strategy": strategy,
        "alcance_n": int(len(cohort)),
        "evar_6m_total": evar_total,
        "costo_total": total_cost,
        "valor_retenido_6m": retained_total,
        "beneficio_neto": net_benefit,
        "roi_pct": roi_pct,
        "tasa_break_even_pct": break_even_pct,
        "efectividad_promedio_pct": avg_eff_pct,
    }


def simulate_roi_scenarios(
    test_df: pd.DataFrame,
    top_fracs: Sequence[float] = (0.05, 0.10, 0.20),
    scenarios: Sequence[str] = ("pesimista", "base", "optimista"),
    assumptions: EconomicAssumptions = EconomicAssumptions(),
) -> dict[str, pd.DataFrame]:
    """Simulate Tiered Retention vs Uniform Voucher across Top K% and sensitivity scenarios."""
    ranked = test_df.sort_values("evar_6m", ascending=False).reset_index(drop=True)
    n_total = len(ranked)

    comparison_rows: list[dict[str, float | int | str]] = []
    tier_rows: list[dict[str, float | int | str]] = []

    for scenario in scenarios:
        eff_map = assumptions.scenario_effectiveness[scenario]
        for frac in top_fracs:
            n_top = max(1, int(np.floor(n_total * frac)))
            cohort = ranked.iloc[:n_top].copy()

            comparison_rows.append(
                _evaluate_cohort(cohort, "Tiered Retention", scenario, frac, assumptions)
            )
            comparison_rows.append(
                _evaluate_cohort(cohort, "Baseline Voucher Uniforme", scenario, frac, assumptions)
            )

            if scenario == "base":
                cohort["eff_base"] = cohort["tier"].map(eff_map).astype(float)
                cohort["retained_base"] = cohort["evar_6m"] * cohort["eff_base"]
                grouped = (
                    cohort.groupby(["tier", "palanca"], observed=True)
                    .agg(
                        alcance_n=("evar_6m", "size"),
                        rev_mean_avg=("rev_Mean", "mean"),
                        prob_cal_avg=("prob_cal_6m", "mean"),
                        evar_6m_total=("evar_6m", "sum"),
                        costo_total=("unit_cost_tiered", "sum"),
                        valor_retenido_6m=("retained_base", "sum"),
                    )
                    .reset_index()
                )
                grouped["top_pct"] = f"Top {int(round(frac * 100))}%"
                grouped["beneficio_neto"] = grouped["valor_retenido_6m"] - grouped["costo_total"]
                grouped["roi_pct"] = np.where(
                    grouped["costo_total"] > 0,
                    grouped["beneficio_neto"] / grouped["costo_total"] * 100.0,
                    0.0,
                )
                grouped["tasa_break_even_pct"] = np.where(
                    grouped["evar_6m_total"] > 0,
                    grouped["costo_total"] / grouped["evar_6m_total"] * 100.0,
                    0.0,
                )
                tier_rows.extend(grouped.to_dict(orient="records"))

    comparison_df = pd.DataFrame(comparison_rows)
    base_comparison_df = comparison_df[comparison_df["scenario"] == "base"].reset_index(drop=True)
    tier_breakdown_df = pd.DataFrame(tier_rows)

    return {
        "ranked_test_df": ranked,
        "comparison_df": base_comparison_df,
        "sensitivity_df": comparison_df,
        "tier_breakdown_df": tier_breakdown_df,
        "assumptions_df": assumptions.to_dataframe(),
    }
