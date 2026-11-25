"""Data loading, validation, outlier control, and hypothesis-driven feature engineering
for the GCI Telecom Retention ('Tiered ROI-Driven Retention') project.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

NON_NEGATIVE_METRICS: tuple[str, ...] = (
    "rev_Mean",
    "mou_Mean",
    "totmrc_Mean",
    "ovrrev_Mean",
    "vceovr_Mean",
    "datovr_Mean",
    "roam_Mean",
    "da_Mean",
    "ovrmou_Mean",
    "custcare_Mean",
    "drop_blk_Mean",
    "attempt_Mean",
    "complete_Mean",
    "eqpdays",
    "uniqsubs",
    "actvsubs",
    "avg3mou",
    "avg6mou",
    "avg3rev",
    "avg6rev",
    "avgrev",
    "avgmou",
)

TWO_SIDED_WINSOR_METRICS: tuple[str, ...] = (
    "change_mou",
    "change_rev",
)


def load_raw_data(data_dir: str | Path = "data/raw") -> pd.DataFrame:
    """Load Client.csv and Record.csv and validate a strict 1:1 join on Customer_ID.

    Parameters
    ----------
    data_dir : str | Path, default="data/raw"
        Directory containing ``Client.csv`` and ``Record.csv``.

    Returns
    -------
    pd.DataFrame
        Merged DataFrame with 100,000 rows and 100 columns.
    """
    base_path = Path(data_dir)
    client_path = base_path / "Client.csv"
    record_path = base_path / "Record.csv"

    if not client_path.exists() or not record_path.exists():
        raise FileNotFoundError(
            f"Expected Client.csv and Record.csv in '{base_path.resolve()}'."
        )

    client = pd.read_csv(client_path, low_memory=False)
    record = pd.read_csv(record_path, low_memory=False)

    if client["Customer_ID"].duplicated().any():
        raise ValueError("Duplicate Customer_ID found in Client.csv.")
    if record["Customer_ID"].duplicated().any():
        raise ValueError("Duplicate Customer_ID found in Record.csv.")

    merged = client.merge(
        record,
        on="Customer_ID",
        how="inner",
        validate="one_to_one",
    )

    if len(merged) != 100_000:
        raise ValueError(
            f"Expected 100,000 rows after 1:1 join, got {len(merged)}."
        )
    if merged["Customer_ID"].duplicated().any():
        raise ValueError("Duplicate Customer_ID found after merge.")

    return merged


def _clip_outliers(
    df: pd.DataFrame,
    non_negative_cols: Iterable[str] = NON_NEGATIVE_METRICS,
    two_sided_cols: Iterable[str] = TWO_SIDED_WINSOR_METRICS,
    lower_q: float = 0.001,
    upper_q: float = 0.999,
) -> pd.DataFrame:
    """Apply controlled winsorization to extreme tail artifacts for EDA and clustering.

    Non-negative billing/usage/count metrics are floored at 0 (removing negative
    equipment-day or credit artifacts) and capped at the ``upper_q`` percentile.
    Two-sided delta metrics (e.g. ``change_mou``) are winsorized at
    ``[lower_q, upper_q]``.
    """
    cleaned = df.copy()

    for col in non_negative_cols:
        if col in cleaned.columns:
            upper_bound = float(cleaned[col].quantile(upper_q))
            cleaned[col] = cleaned[col].clip(lower=0.0, upper=upper_bound)

    for col in two_sided_cols:
        if col in cleaned.columns:
            lower_bound = float(cleaned[col].quantile(lower_q))
            upper_bound = float(cleaned[col].quantile(upper_q))
            cleaned[col] = cleaned[col].clip(lower=lower_bound, upper=upper_bound)

    return cleaned


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create leakage-free, hypothesis-traceable derived features.

    Note: Informative missingness flags are computed from the current column
    nullability prior to any downstream imputation.
    """
    feat = df.copy()

    # 1. Informative missingness flags (captured before any imputation)
    feat["is_missing_change_mou"] = feat["change_mou"].isna().astype(int)
    feat["is_missing_rev_Mean"] = feat["rev_Mean"].isna().astype(int)
    feat["is_missing_avg6mou"] = feat["avg6mou"].isna().astype(int)

    # 2. Billing structure & overage shock (safe division when rev_Mean > 0)
    valid_rev = feat["rev_Mean"] > 0
    feat["overage_share"] = np.where(
        valid_rev,
        (feat["ovrrev_Mean"] / feat["rev_Mean"]).clip(lower=0.0, upper=1.0),
        np.nan,
    )
    feat["mrc_share"] = np.where(
        valid_rev,
        (feat["totmrc_Mean"] / feat["rev_Mean"]).clip(lower=0.0, upper=1.5),
        np.nan,
    )
    feat["rev_per_mou"] = np.where(
        feat["rev_Mean"].notna() & feat["mou_Mean"].notna(),
        feat["rev_Mean"] / (feat["mou_Mean"] + 1.0),
        np.nan,
    )

    # 3. Household / account line contagion
    feat["inactive_subs"] = (feat["uniqsubs"] - feat["actvsubs"]).clip(lower=0.0)

    # 4. Equipment aging & handset lifecycle relative to tenure
    eqp_nonneg = feat["eqpdays"].clip(lower=0.0)
    feat["eqp_to_tenure_ratio"] = eqp_nonneg / (feat["months"] * 30.4 + 1.0)

    # 5. Network quality & call completion friction
    feat["drop_blk_rate"] = feat["drop_blk_Mean"] / (feat["attempt_Mean"] + 1.0)
    feat["completion_rate"] = feat["complete_Mean"] / (feat["attempt_Mean"] + 1.0)

    # 6. Short-vs-medium term usage momentum (3m vs 6m)
    feat["mou_trend_3v6"] = (feat["avg3mou"] - feat["avg6mou"]) / (
        feat["avg6mou"] + 1.0
    )

    return feat


def load_and_prepare(
    data_dir: str | Path = "data/raw",
    clip_outliers: bool = True,
) -> pd.DataFrame:
    """Load raw tables, apply controlled outlier winsorization, and build features.

    Parameters
    ----------
    data_dir : str | Path, default="data/raw"
        Directory containing ``Client.csv`` and ``Record.csv``.
    clip_outliers : bool, default=True
        Whether to winsorize extreme tail artifacts for visualization and clustering.

    Returns
    -------
    pd.DataFrame
        Enriched DataFrame ready for EDA, segmentation, and modeling.
    """
    raw_df = load_raw_data(data_dir)

    # Capture raw missingness flags before any cleaning, then clean extreme tails
    # and compute derived features on the stabilized metrics.
    if clip_outliers:
        prepared_df = _clip_outliers(raw_df)
    else:
        prepared_df = raw_df.copy()

    prepared_df = build_features(prepared_df)
    return prepared_df
