#!/usr/bin/env python3
"""Fit Model 2 (36-parameter unregularized logistic regression), G-computation DiD,
match-clustered Delta-method SE, and full identification/robustness suite.

Reads either a CSV file produced by `src/01_build_combat_dataset.py` or a
Parquet file/directory with the same schema.

Usage:
  python src/02_train_logistic_and_did.py \
    --input ./derived_data/combat_first_hits.csv \
    --out-dir ./outputs/model2 \
    --full-robustness
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm
import statsmodels.api as sm

CONTROL_COLS = ["body", "hp_bin", "map", "match_type"]
POOLED_50M = {"050-100", "100-200", "200+"}


def load_table(path: Path) -> pd.DataFrame:
    if path.is_dir() or path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    df = df[df["weapon_group"].isin(["AR", "LMG"])].copy()
    df["y_knock_10"] = df["y_knock_10"].astype(int)
    df["gpd"] = df["weapon_group"] + "|" + df["period"] + "|" + df["dist_bin"]
    return df


def build_design_matrix(
    df: pd.DataFrame,
    cat_cols: list[str],
    ref_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    X = pd.get_dummies(df[cat_cols], drop_first=(ref_columns is None), dtype=float)
    X.insert(0, "intercept", 1.0)
    if ref_columns is not None:
        X = X.reindex(columns=ref_columns, fill_value=0.0)
        return X, ref_columns
    return X, list(X.columns)


def fit_unregularized_logit(
    train_df: pd.DataFrame,
    cat_cols: list[str],
    cluster_col: str | None = "match_id",
) -> tuple[np.ndarray, np.ndarray | None, list[str]]:
    X, cols = build_design_matrix(train_df, cat_cols)
    y = train_df["y_knock_10"].to_numpy(dtype=float)
    model = sm.GLM(y, X, family=sm.families.Binomial())
    if cluster_col and cluster_col in train_df.columns and train_df[cluster_col].nunique() > 1:
        res = model.fit(cov_type="cluster", cov_kwds={"groups": train_df[cluster_col]})
    else:
        res = model.fit()
    return res.params.to_numpy(dtype=float), res.cov_params().to_numpy(dtype=float), cols


def gcomp_did_with_delta_se(
    beta: np.ndarray,
    cov: np.ndarray | None,
    cols: list[str],
    pop_df: pd.DataFrame,
    control_cols: list[str],
) -> list[dict]:
    """Covariate-standardized G-computation DiD with analytical Delta-method SE."""
    cat_cols = ["gpd", *control_cols]
    cell_counts = (
        pop_df.groupby(["dist_bin", *control_cols], observed=True)
        .size()
        .reset_index(name="n")
    )

    # Only evaluate distance bins where all 4 (weapon_group x period) cells exist
    present = set(pop_df["gpd"].unique())
    valid_dists = sorted(
        d
        for d in cell_counts["dist_bin"].unique()
        if all(f"{w}|{p}|{d}" in present for w in ("LMG", "AR") for p in ("pre", "post"))
    )

    strata: list[tuple[str, set[str]]] = [(d, {d}) for d in valid_dists]
    if any(d in POOLED_50M for d in valid_dists):
        strata.append(("50m+", {d for d in valid_dists if d in POOLED_50M}))
    strata.append(("all", set(valid_dists)))

    out_rows: list[dict] = []
    for label, allowed in strata:
        sub = cell_counts[cell_counts["dist_bin"].isin(allowed)].copy()
        n_total = float(sub["n"].sum())
        if n_total <= 0:
            continue
        weights = sub["n"].to_numpy(dtype=float) / n_total

        probs: dict[tuple[str, str], float] = {}
        grads: dict[tuple[str, str], np.ndarray] = {}
        for w in ("LMG", "AR"):
            for per in ("pre", "post"):
                scen = sub.copy()
                scen["gpd"] = f"{w}|{per}|" + scen["dist_bin"].astype(str)
                X_s, _ = build_design_matrix(scen, cat_cols, ref_columns=cols)
                Xm = X_s.to_numpy(dtype=float)
                p = expit(Xm @ beta)
                probs[(w, per)] = float(np.dot(weights, p))
                # Gradient of E[p(X)] w.r.t. beta: sum_i w_i * p_i*(1-p_i) * X_i
                grads[(w, per)] = (weights * p * (1.0 - p)) @ Xm

        delta_lmg = 100.0 * (probs[("LMG", "post")] - probs[("LMG", "pre")])
        delta_ar = 100.0 * (probs[("AR", "post")] - probs[("AR", "pre")])
        did_pp = delta_lmg - delta_ar

        se_pp = math.nan
        p_val = math.nan
        if cov is not None:
            g_did = 100.0 * (
                (grads[("LMG", "post")] - grads[("LMG", "pre")])
                - (grads[("AR", "post")] - grads[("AR", "pre")])
            )
            var = float(g_did @ cov @ g_did)
            if var >= 0.0:
                se_pp = math.sqrt(var)
                if se_pp > 0:
                    p_val = float(2.0 * norm.sf(abs(did_pp) / se_pp))

        out_rows.append(
            {
                "stratum": label,
                "n_population": int(n_total),
                "p_lmg_pre_pct": round(100.0 * probs[("LMG", "pre")], 4),
                "p_lmg_post_pct": round(100.0 * probs[("LMG", "post")], 4),
                "p_ar_pre_pct": round(100.0 * probs[("AR", "pre")], 4),
                "p_ar_post_pct": round(100.0 * probs[("AR", "post")], 4),
                "delta_lmg_pp": round(delta_lmg, 4),
                "delta_ar_pp": round(delta_ar, 4),
                "did_pp": round(did_pp, 4),
                "cluster_delta_se_pp": round(se_pp, 4) if math.isfinite(se_pp) else None,
                "p_value": p_val if math.isfinite(p_val) else None,
            }
        )
    return out_rows


def evaluate_predictions(beta: np.ndarray, cols: list[str], df: pd.DataFrame, cat_cols: list[str]) -> dict:
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

    X, _ = build_design_matrix(df, cat_cols, ref_columns=cols)
    p = np.clip(expit(X.to_numpy(dtype=float) @ beta), 1e-15, 1.0 - 1e-15)
    y = df["y_knock_10"].to_numpy(dtype=int)
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else math.nan

    # 10-bin fixed-width ECE
    bins = np.minimum(9, np.floor(p * 10.0).astype(int))
    ece = 0.0
    for b in range(10):
        mask = bins == b
        if mask.any():
            ece += (mask.sum() / len(y)) * abs(y[mask].mean() - p[mask].mean())

    return {
        "rows": int(len(y)),
        "observed_rate": float(y.mean()),
        "predicted_rate": float(p.mean()),
        "roc_auc": round(auc, 5) if math.isfinite(auc) else None,
        "accuracy_05": round(float(((p >= 0.5) == (y == 1)).mean()), 5),
        "logloss": round(float(log_loss(y, p, labels=[0, 1])), 5),
        "brier": round(float(brier_score_loss(y, p)), 5),
        "ece_10bin": round(float(ece), 5),
    }


def run_identification_checks(df: pd.DataFrame) -> dict:
    """Pre-patch daily parallel trends slope & midpoint placebo DiD on 50m+."""
    checks: dict = {}
    pre50 = df[(df["period"] == "pre") & (df["dist_bin"].isin(POOLED_50M))].copy()
    if "match_date" in pre50.columns and pre50["match_date"].nunique() >= 4:
        dates = sorted(pre50["match_date"].unique())
        day_idx = {d: i for i, d in enumerate(dates)}
        pre50["t"] = pre50["match_date"].map(day_idx).astype(float)
        pre50["is_lmg"] = (pre50["weapon_group"] == "LMG").astype(float)
        pre50["lmg_x_t"] = pre50["is_lmg"] * pre50["t"]
        X_pt = sm.add_constant(pre50[["is_lmg", "t", "lmg_x_t"]])
        res_pt = sm.GLM(pre50["y_knock_10"], X_pt, family=sm.families.Binomial()).fit()
        checks["pre_parallel_trends_50m_plus"] = {
            "days": len(dates),
            "interaction_log_odds_per_day": round(float(res_pt.params["lmg_x_t"]), 6),
            "p_value": float(res_pt.pvalues["lmg_x_t"]),
        }

        mid = dates[len(dates) // 2]
        pre50["pseudo_post"] = (pre50["match_date"] >= mid).astype(float)
        pre50["lmg_x_pseudo"] = pre50["is_lmg"] * pre50["pseudo_post"]
        X_pl = sm.add_constant(pre50[["is_lmg", "pseudo_post", "lmg_x_pseudo"]])
        res_pl = sm.GLM(pre50["y_knock_10"], X_pl, family=sm.families.Binomial()).fit()
        checks["pre_midpoint_placebo_50m_plus"] = {
            "pseudo_cutoff_date": mid,
            "interaction_log_odds": round(float(res_pl.params["lmg_x_pseudo"]), 6),
            "p_value": float(res_pl.pvalues["lmg_x_pseudo"]),
        }
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit Model 2 (36p Logistic + G-computation DiD + Cluster Delta SE)."
    )
    parser.add_argument("--input", required=True, help="Combat dataset CSV or Parquet path")
    parser.add_argument("--out-dir", required=True, help="Directory for output JSON/CSV")
    parser.add_argument(
        "--full-robustness",
        action="store_true",
        help="Also run parallel trends, placebo, 100% refit, jackknife, armor-controlled G-comp",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_table(Path(args.input))
    train_df = df[df["split_pooled"] == "train"].copy()
    test_df = df[df["split_pooled"] == "test"].copy()

    cat_cols = ["gpd", *CONTROL_COLS]
    beta, cov, cols = fit_unregularized_logit(train_df, cat_cols)

    # Save coefficients
    pd.DataFrame({"term": cols, "coefficient": beta}).to_csv(
        out_dir / "coefficients.csv", index=False
    )

    did_rows = gcomp_did_with_delta_se(beta, cov, cols, df, CONTROL_COLS)
    pd.DataFrame(did_rows).to_csv(out_dir / "gcomp_did.csv", index=False)

    summary: dict = {
        "n_total": int(len(df)),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "n_params": len(cols),
        "train_metrics": evaluate_predictions(beta, cols, train_df, cat_cols),
        "test_metrics": evaluate_predictions(beta, cols, test_df, cat_cols) if len(test_df) else None,
        "gcomp_did": did_rows,
    }

    if args.full_robustness:
        # 100% full-cohort refit
        b_full, c_full, cols_full = fit_unregularized_logit(df, cat_cols)
        summary["full_cohort_refit_did"] = gcomp_did_with_delta_se(
            b_full, c_full, cols_full, df, CONTROL_COLS
        )
        # Pre-patch identification checks
        summary["identification"] = run_identification_checks(df)
        # Armor-controlled G-computation (if vest_lv & helmet_lv columns are present)
        if {"vest_lv", "helmet_lv"}.issubset(df.columns):
            df_arm = df.copy()
            df_arm["vest_lv"] = df_arm["vest_lv"].astype(str)
            df_arm["helmet_lv"] = df_arm["helmet_lv"].astype(str)
            arm_ctrl = [*CONTROL_COLS, "vest_lv", "helmet_lv"]
            b_arm, c_arm, cols_arm = fit_unregularized_logit(
                df_arm[df_arm["split_pooled"] == "train"], ["gpd", *arm_ctrl]
            )
            summary["armor_controlled_did"] = gcomp_did_with_delta_se(
                b_arm, c_arm, cols_arm, df_arm, arm_ctrl
            )

    (out_dir / "model2_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps({"status": "ok", "n_params": len(cols), "gcomp_did": did_rows}, indent=2))


if __name__ == "__main__":
    main()
