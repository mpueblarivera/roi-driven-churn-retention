"""Behavioral, billing, equipment, and household archetype segmentation
for the GCI Telecom Retention ('Tiered ROI-Driven Retention') project.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ARCHETYPE_FEATURES: tuple[str, ...] = (
    "rev_Mean",
    "totmrc_Mean",
    "overage_share",
    "mou_Mean",
    "change_mou",
    "eqpdays",
    "custcare_Mean",
    "inactive_subs",
    "months",
)

QUARTILE_LABELS: tuple[str, ...] = ("Q1", "Q2", "Q3", "Q4")


def _preprocess_features(
    df: pd.DataFrame,
    features: Sequence[str] = ARCHETYPE_FEATURES,
    lower_q: float = 0.01,
    upper_q: float = 0.99,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Winsorize (p1-p99), median-impute, and standardize clustering features.

    Explicitly excludes ``churn`` and any target columns from the feature matrix.
    """
    missing_cols = [col for col in features if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required archetype features: {missing_cols}")

    work = df[list(features)].copy()
    for col in features:
        q_low = float(work[col].quantile(lower_q))
        q_high = float(work[col].quantile(upper_q))
        work[col] = work[col].clip(lower=q_low, upper=q_high)

    imputer = SimpleImputer(strategy="median")
    imputed = imputer.fit_transform(work)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(imputed)
    return scaled, work


def evaluate_k_candidates(
    X_scaled: np.ndarray,
    k_range: Sequence[int] = (3, 4, 5, 6),
    random_state: int = 42,
    silhouette_sample_size: int = 10_000,
) -> pd.DataFrame:
    """Evaluate KMeans across candidate K values using Inertia and Silhouette Score."""
    records: list[dict[str, float | int]] = []
    sample_n = min(silhouette_sample_size, len(X_scaled))

    for k in k_range:
        model = KMeans(n_clusters=int(k), random_state=random_state, n_init=10)
        labels = model.fit_predict(X_scaled)
        sil = float(
            silhouette_score(
                X_scaled,
                labels,
                sample_size=sample_n,
                random_state=random_state,
            )
        )
        records.append(
            {
                "k": int(k),
                "inertia": float(model.inertia_),
                "silhouette_score": sil,
            }
        )

    return pd.DataFrame(records)


def _assign_business_labels(df: pd.DataFrame, cluster_col: str = "archetype_id") -> dict[int, str]:
    """Map numeric cluster IDs to interpretable telecom retention archetype names."""
    profile = df.groupby(cluster_col).agg(
        inactive_subs=("inactive_subs", "mean"),
        eqpdays=("eqpdays", "mean"),
        overage_share=("overage_share", "mean"),
        rev_Mean=("rev_Mean", "mean"),
    )

    remaining = set(profile.index.tolist())
    mapping: dict[int, str] = {}

    if len(remaining) >= 5:
        household_id = int(profile.loc[list(remaining), "inactive_subs"].idxmax())
        mapping[household_id] = "Household Contagion Risk"
        remaining.remove(household_id)

        aging_id = int(profile.loc[list(remaining), "eqpdays"].idxmax())
        mapping[aging_id] = "Aging-Handset Veterans"
        remaining.remove(aging_id)

        overage_id = int(profile.loc[list(remaining), "overage_share"].idxmax())
        mapping[overage_id] = "Overage-Shocked Subscribers"
        remaining.remove(overage_id)

        power_id = int(profile.loc[list(remaining), "rev_Mean"].idxmax())
        mapping[power_id] = "Power Heavy-Care Users"
        remaining.remove(power_id)

        for idx, cid in enumerate(sorted(remaining)):
            mapping[int(cid)] = "Core Steady Base" if idx == 0 else f"Segment {cid}"
    else:
        for cid in sorted(remaining):
            mapping[int(cid)] = f"Archetype {cid}"

    return mapping


def build_archetype_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-archetype summary table with size, share, billing, usage, and churn."""
    total_n = len(df)
    summary = (
        df.groupby("archetype", observed=True)
        .agg(
            n=("Customer_ID", "count") if "Customer_ID" in df.columns else ("archetype", "count"),
            rev_Mean=("rev_Mean", "mean"),
            totmrc_Mean=("totmrc_Mean", "mean"),
            ovrrev_Mean=("ovrrev_Mean", "mean"),
            eqpdays=("eqpdays", "mean"),
            inactive_subs=("inactive_subs", "mean"),
            custcare_Mean=("custcare_Mean", "mean"),
            churn_rate=("churn", "mean"),
        )
        .reset_index()
    )
    summary["%"] = (summary["n"] / total_n) * 100.0

    ordered_cols = [
        "archetype",
        "n",
        "%",
        "rev_Mean",
        "totmrc_Mean",
        "ovrrev_Mean",
        "eqpdays",
        "inactive_subs",
        "custcare_Mean",
        "churn_rate",
    ]
    summary = summary[ordered_cols].sort_values("rev_Mean", ascending=False).reset_index(drop=True)
    return summary


def compute_quartile_crosstab(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-tabulate archetypes against revenue quartiles (Q1-Q4) with row shares."""
    if "rev_quartile" not in df.columns:
        raise ValueError("Expected 'rev_quartile' column in DataFrame.")

    counts = pd.crosstab(df["archetype"], df["rev_quartile"])
    shares = pd.crosstab(df["archetype"], df["rev_quartile"], normalize="index") * 100.0
    shares.columns = [f"{col}_pct" for col in shares.columns]
    return pd.concat([counts, shares.round(2)], axis=1)


def fit_archetypes(
    df: pd.DataFrame,
    n_clusters: int = 5,
    k_range: Sequence[int] = (3, 4, 5, 6),
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit KMeans behavioral archetypes and return labeled DataFrame and summary table.

    Parameters
    ----------
    df : pd.DataFrame
        Prepared DataFrame from ``src.data_prep.load_and_prepare``.
    n_clusters : int, default=5
        Selected optimal number of archetypes balancing Silhouette Score and
        business interpretability (K=5 separates Overage-Shocked from Power Heavy-Care).
    k_range : Sequence[int], default=(3, 4, 5, 6)
        Candidate K values evaluated for Silhouette Score and Inertia.
    random_state : int, default=42
        Random seed for reproducibility.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``(out, summary)`` where ``out`` includes ``archetype_id``, ``archetype``,
        and ``rev_quartile`` (Q1-Q4), and ``summary`` contains per-archetype metrics
        plus ``k_evaluation`` and ``quartile_crosstab`` in ``summary.attrs``.
    """
    X_scaled, _ = _preprocess_features(df, features=ARCHETYPE_FEATURES)
    k_eval = evaluate_k_candidates(X_scaled, k_range=k_range, random_state=random_state)

    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    out = df.copy()
    out["archetype_id"] = model.fit_predict(X_scaled)

    label_map = _assign_business_labels(out, cluster_col="archetype_id")
    out["archetype"] = out["archetype_id"].map(label_map)
    out["rev_quartile"] = pd.qcut(
        out["rev_Mean"],
        q=4,
        labels=list(QUARTILE_LABELS),
        duplicates="drop",
    )

    summary = build_archetype_summary(out)
    quartile_ct = compute_quartile_crosstab(out)

    summary.attrs["k_evaluation"] = k_eval
    summary.attrs["selected_k"] = n_clusters
    summary.attrs["quartile_crosstab"] = quartile_ct

    return out, summary
