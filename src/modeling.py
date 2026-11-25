"""Modeling, cross-validation, calibration, lift analysis, and SHAP explainability
for the GCI Telecom Retention ('Tiered ROI-Driven Retention') project.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier

TARGET_COL = "churn"
ID_COL = "Customer_ID"
REVENUE_COL = "rev_Mean"

# Domain classification of features into actionable (Intervenible) vs structural/demographic (No intervenible)
INTERVENIBLE_FEATURES: frozenset[str] = frozenset(
    {
        # Billing, overage, and plan structure
        "rev_Mean",
        "totmrc_Mean",
        "ovrrev_Mean",
        "vceovr_Mean",
        "datovr_Mean",
        "ovrmou_Mean",
        "roam_Mean",
        "da_Mean",
        "overage_share",
        "mrc_share",
        "rev_per_mou",
        "change_rev",
        "change_mou",
        "mou_Mean",
        "mou_cvce_Mean",
        "mou_cdat_Mean",
        "mou_rvce_Mean",
        "mou_opkv_Mean",
        "mou_peav_Mean",
        "mou_pead_Mean",
        "mou_opkd_Mean",
        "mou_iwyl_Mean",
        "mou_trend_3v6",
        "avg3mou",
        "avg6mou",
        "avg3rev",
        "avg6rev",
        "avgrev",
        "avgmou",
        "avg3qty",
        "avg6qty",
        "avgqty",
        # Equipment & handset lifecycle (upgrade/subsidy offers)
        "eqpdays",
        "eqp_to_tenure_ratio",
        "phones",
        "models",
        "hnd_price",
        "hnd_webcap",
        "refurb_new",
        "dualband",
        # Service quality & customer care friction
        "custcare_Mean",
        "ccrndmou_Mean",
        "cc_mou_Mean",
        "drop_blk_Mean",
        "drop_vce_Mean",
        "drop_dat_Mean",
        "blck_vce_Mean",
        "blck_dat_Mean",
        "drop_blk_rate",
        "completion_rate",
        "attempt_Mean",
        "complete_Mean",
        "unan_vce_Mean",
        "unan_dat_Mean",
        "comp_vce_Mean",
        "comp_dat_Mean",
        "plcd_vce_Mean",
        "plcd_dat_Mean",
        # Account/contract & multi-line retention levers
        "actvsubs",
        "uniqsubs",
        "inactive_subs",
        "asl_flag",
        "crclscod",
    }
)


def classify_intervenability(feature_name: str) -> str:
    """Classify a feature as 'Intervenible' or 'No intervenible'."""
    return "Intervenible" if feature_name in INTERVENIBLE_FEATURES else "No intervenible"


def _split_feature_types(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    id_col: str = ID_COL,
) -> tuple[list[str], list[str]]:
    """Return numeric and categorical feature column lists excluding target and ID."""
    excluded = {target_col, id_col}
    feature_cols = [c for c in df.columns if c not in excluded]
    num_cols = (
        df[feature_cols].select_dtypes(include=["number", "bool"]).columns.tolist()
    )
    cat_cols = [c for c in feature_cols if c not in set(num_cols)]
    return num_cols, cat_cols


def _build_linear_preprocessor(
    num_cols: list[str],
    cat_cols: list[str],
) -> ColumnTransformer:
    """Build imputation + scaling + one-hot encoding preprocessor for linear models."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


def _build_tree_preprocessor(
    num_cols: list[str],
    cat_cols: list[str],
) -> ColumnTransformer:
    """Build imputation + ordinal encoding preprocessor preserving 1:1 feature names."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            (
                "ord",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-1,
                ),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


def _build_models(
    num_cols: list[str],
    cat_cols: list[str],
    random_state: int = 42,
) -> dict[str, Pipeline]:
    """Instantiate the three candidate model pipelines."""
    logreg_pipe = Pipeline(
        steps=[
            ("prep", _build_linear_preprocessor(num_cols, cat_cols)),
            (
                "clf",
                LogisticRegression(
                    max_iter=500,
                    tol=1e-3,
                    C=1.0,
                    solver="lbfgs",
                    random_state=random_state,
                ),
            ),
        ]
    )

    xgb_pipe = Pipeline(
        steps=[
            ("prep", _build_tree_preprocessor(num_cols, cat_cols)),
            (
                "clf",
                XGBClassifier(
                    n_estimators=250,
                    learning_rate=0.05,
                    max_depth=5,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    eval_metric="logloss",
                    tree_method="hist",
                    n_jobs=-1,
                    random_state=random_state,
                ),
            ),
        ]
    )

    lgbm_pipe = Pipeline(
        steps=[
            ("prep", _build_tree_preprocessor(num_cols, cat_cols)),
            (
                "clf",
                LGBMClassifier(
                    n_estimators=250,
                    learning_rate=0.05,
                    num_leaves=31,
                    subsample_for_bin=50000,
                    colsample_bytree=0.8,
                    subsample=0.8,
                    subsample_freq=1,
                    n_jobs=-1,
                    random_state=random_state,
                    verbose=-1,
                ),
            ),
        ]
    )

    return {
        "LogisticRegression": logreg_pipe,
        "XGBClassifier": xgb_pipe,
        "LGBMClassifier": lgbm_pipe,
    }


def precision_at_k(
    y_true: np.ndarray | pd.Series,
    y_score: np.ndarray | pd.Series,
    k_frac: float,
) -> float:
    """Compute Precision@k% by ranking observations descending on y_score."""
    y_true_arr = np.asarray(y_true)
    y_score_arr = np.asarray(y_score)
    n_top = max(1, int(np.floor(len(y_true_arr) * k_frac)))
    top_idx = np.argsort(y_score_arr)[::-1][:n_top]
    return float(y_true_arr[top_idx].mean())


def compute_decile_lift(
    y_true: np.ndarray | pd.Series,
    score: np.ndarray | pd.Series,
    rev_mean: np.ndarray | pd.Series | None = None,
    n_deciles: int = 10,
) -> pd.DataFrame:
    """Compute decile-level lift and cumulative capture table (decile 1 = highest score)."""
    eval_df = pd.DataFrame(
        {
            "y_true": np.asarray(y_true, dtype=float),
            "score": np.asarray(score, dtype=float),
        }
    )
    if rev_mean is not None:
        eval_df["rev_mean"] = np.asarray(rev_mean, dtype=float)
    else:
        eval_df["rev_mean"] = 0.0

    # Rank-based decile assignment guarantees equal-sized deciles even with ties
    ranks = eval_df["score"].rank(method="first", ascending=False)
    eval_df["decile"] = pd.qcut(ranks, q=n_deciles, labels=range(1, n_deciles + 1)).astype(int)

    overall_churn_rate = float(eval_df["y_true"].mean())
    total_churners = float(eval_df["y_true"].sum())
    eval_df["actual_rev_lost"] = eval_df["y_true"] * eval_df["rev_mean"]
    total_rev_lost = float(eval_df["actual_rev_lost"].sum())

    grouped = (
        eval_df.groupby("decile", observed=True)
        .agg(
            n_customers=("y_true", "size"),
            n_churners=("y_true", "sum"),
            churn_rate=("y_true", "mean"),
            mean_score=("score", "mean"),
            mean_rev=("rev_mean", "mean"),
            actual_rev_lost=("actual_rev_lost", "sum"),
        )
        .reset_index()
        .sort_values("decile")
    )

    grouped["lift"] = grouped["churn_rate"] / overall_churn_rate
    grouped["cum_churners"] = grouped["n_churners"].cumsum()
    grouped["cum_churn_capture_pct"] = (
        100.0 * grouped["cum_churners"] / total_churners if total_churners > 0 else 0.0
    )
    grouped["cum_rev_lost"] = grouped["actual_rev_lost"].cumsum()
    grouped["cum_rev_capture_pct"] = (
        100.0 * grouped["cum_rev_lost"] / total_rev_lost if total_rev_lost > 0 else 0.0
    )
    return grouped


def _extract_positive_shap(shap_values: Any) -> np.ndarray:
    """Normalize SHAP output across versions/models to shape (n_samples, n_features)."""
    if isinstance(shap_values, list):
        return np.asarray(shap_values[1])
    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def compute_shap_drivers(
    best_pipeline: Pipeline,
    X_test: pd.DataFrame,
    sample_size: int = 2000,
    random_state: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Compute TreeExplainer SHAP values on a test sample and classify driver intervenability."""
    n_sample = min(sample_size, len(X_test))
    X_sample_raw = X_test.sample(n=n_sample, random_state=random_state)
    X_sample_tx = best_pipeline.named_steps["prep"].transform(X_sample_raw)
    if not isinstance(X_sample_tx, pd.DataFrame):
        feature_names = best_pipeline.named_steps["prep"].get_feature_names_out()
        X_sample_tx = pd.DataFrame(X_sample_tx, columns=feature_names, index=X_sample_raw.index)

    clf = best_pipeline.named_steps["clf"]
    explainer = shap.TreeExplainer(clf)
    raw_shap = explainer.shap_values(X_sample_tx)
    shap_arr = _extract_positive_shap(raw_shap)

    mean_abs_shap = np.abs(shap_arr).mean(axis=0)
    mean_shap = shap_arr.mean(axis=0)

    # Directionality: correlation between feature value and SHAP contribution
    corrs: list[float] = []
    for idx, col in enumerate(X_sample_tx.columns):
        vals = X_sample_tx[col].to_numpy(dtype=float)
        s_vals = shap_arr[:, idx]
        if np.std(vals) < 1e-12 or np.std(s_vals) < 1e-12:
            corrs.append(0.0)
        else:
            corrs.append(float(np.corrcoef(vals, s_vals)[0, 1]))

    shap_summary = (
        pd.DataFrame(
            {
                "feature": X_sample_tx.columns.tolist(),
                "mean_abs_shap": mean_abs_shap,
                "mean_shap": mean_shap,
                "direction_corr": corrs,
                "intervenability": [
                    classify_intervenability(c) for c in X_sample_tx.columns
                ],
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    return shap_summary, shap_arr, X_sample_tx


def run_experiments(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    id_col: str = ID_COL,
    revenue_col: str = REVENUE_COL,
    test_size: float = 0.2,
    n_splits: int = 5,
    shap_sample_size: int = 2000,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run stratified train/test split, 5-fold CV comparison, calibration/lift evaluation,
    and SHAP driver analysis on the best model.
    """
    num_cols, cat_cols = _split_feature_types(df, target_col=target_col, id_col=id_col)
    feature_cols = num_cols + cat_cols

    X = df[feature_cols]
    y = df[target_col].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    # Fill any rare missing rev_Mean in test using train median for EVaR ranking
    if revenue_col in df.columns:
        train_rev_median = float(X_train[revenue_col].median())
        test_rev = X_test[revenue_col].fillna(train_rev_median).clip(lower=0.0).to_numpy()
    else:
        test_rev = np.ones(len(X_test), dtype=float)

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    models = _build_models(num_cols, cat_cols, random_state=random_state)

    metrics_rows: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    lift_by_prob: dict[str, pd.DataFrame] = {}
    lift_by_evar: dict[str, pd.DataFrame] = {}

    test_preds = pd.DataFrame(index=X_test.index)
    if id_col in df.columns:
        test_preds[id_col] = df.loc[X_test.index, id_col]
    test_preds["y_true"] = y_test.to_numpy()
    test_preds[revenue_col] = test_rev

    for name, pipe in models.items():
        fold_aucs: list[float] = []
        for tr_idx, val_idx in cv.split(X_train, y_train):
            X_tr_fold = X_train.iloc[tr_idx]
            y_tr_fold = y_train.iloc[tr_idx]
            X_val_fold = X_train.iloc[val_idx]
            y_val_fold = y_train.iloc[val_idx]

            pipe.fit(X_tr_fold, y_tr_fold)
            val_prob = pipe.predict_proba(X_val_fold)[:, 1]
            fold_aucs.append(float(roc_auc_score(y_val_fold, val_prob)))

        # Refit on full training split and evaluate on holdout test split
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

        test_prob = pipe.predict_proba(X_test)[:, 1]
        test_evar = test_prob * test_rev
        test_preds[f"prob_{name}"] = test_prob
        test_preds[f"evar_{name}"] = test_evar

        decile_prob = compute_decile_lift(y_test, test_prob, rev_mean=test_rev)
        decile_evar = compute_decile_lift(y_test, test_evar, rev_mean=test_rev)
        lift_by_prob[name] = decile_prob
        lift_by_evar[name] = decile_evar

        metrics_rows.append(
            {
                "model": name,
                "cv_roc_auc_mean": float(np.mean(fold_aucs)),
                "cv_roc_auc_std": float(np.std(fold_aucs)),
                "test_roc_auc": float(roc_auc_score(y_test, test_prob)),
                "test_pr_auc": float(average_precision_score(y_test, test_prob)),
                "test_brier": float(brier_score_loss(y_test, test_prob)),
                "precision_at_5pct": precision_at_k(y_test, test_prob, 0.05),
                "precision_at_10pct": precision_at_k(y_test, test_prob, 0.10),
                "precision_at_20pct": precision_at_k(y_test, test_prob, 0.20),
                "top_decile_lift_prob": float(
                    decile_prob.loc[decile_prob["decile"] == 1, "lift"].iloc[0]
                ),
                "top_decile_lift_evar": float(
                    decile_evar.loc[decile_evar["decile"] == 1, "lift"].iloc[0]
                ),
            }
        )

    metrics_df = (
        pd.DataFrame(metrics_rows)
        .sort_values("cv_roc_auc_mean", ascending=False)
        .reset_index(drop=True)
    )

    # Select best tree-based model (or overall best) for TreeExplainer SHAP
    best_model_name = str(metrics_df.iloc[0]["model"])
    best_pipeline = fitted_pipelines[best_model_name]

    shap_summary_df, shap_values, shap_sample = compute_shap_drivers(
        best_pipeline=best_pipeline,
        X_test=X_test,
        sample_size=shap_sample_size,
        random_state=random_state,
    )

    return {
        "metrics_df": metrics_df,
        "best_model_name": best_model_name,
        "best_pipeline": best_pipeline,
        "pipelines": fitted_pipelines,
        "test_predictions": test_preds,
        "lift_by_prob": lift_by_prob,
        "lift_by_evar": lift_by_evar,
        "shap_summary_df": shap_summary_df,
        "shap_values": shap_values,
        "shap_sample": shap_sample,
    }
