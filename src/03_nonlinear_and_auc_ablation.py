#!/usr/bin/env python3
"""Compare linear vs. nonlinear S/T-learners and run 3-stage AUC information ablation.

Supports two execution engines:
  1. --engine sklearn:
       - Main Logistic (36p, unregularized)
       - Extended Logistic M0b (pairwise covariate interactions, unregularized)
       - Unregularized HistGradientBoostingClassifier S-learner (pooled)
       - Unregularized HistGradientBoostingClassifier 4-cell T-learner (LMG/AR x pre/post)
       - 3-stage AUC feature-addition ablation (7 binned categoricals -> +dist_m/hp0 -> +armor)
  2. --engine spark (Apache Spark 3.5.9):
       - Exact full-scale benchmark of Main Logistic vs. Random Forest (100 trees, depth 10)
         vs. GBT (60 iter, depth 6) on the identical 8:1:1 match split.

Usage:
  python src/03_nonlinear_and_auc_ablation.py --engine sklearn \
    --input ./derived_data/combat_first_hits.csv --out-dir ./outputs/nonlinear_sklearn

  spark-submit src/03_nonlinear_and_auc_ablation.py --engine spark \
    --input /path/to/model2_train_table_parquet --out-dir ./outputs/nonlinear_spark
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

CONTROL = ["body", "hp_bin", "map", "match_type"]
POOLED_50M = {"050-100", "100-200", "200+"}


def run_sklearn_engine(input_path: Path, out_dir: Path) -> None:
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
    from sklearn.preprocessing import OneHotEncoder

    df = pd.read_parquet(input_path) if (input_path.is_dir() or input_path.suffix == ".parquet") else pd.read_csv(input_path)
    df = df[df["weapon_group"].isin(["AR", "LMG"])].copy()
    df["y_knock_10"] = df["y_knock_10"].astype(int)
    df["gpd"] = df["weapon_group"] + "|" + df["period"] + "|" + df["dist_bin"]

    train = df[df["split_pooled"] == "train"].copy()
    test = df[df["split_pooled"] == "test"].copy()
    if len(test) == 0:
        test = train.copy()

    def eval_probs(y_true: np.ndarray, p: np.ndarray) -> dict:
        p = np.clip(p, 1e-15, 1.0 - 1e-15)
        auc = float(roc_auc_score(y_true, p)) if len(np.unique(y_true)) == 2 else math.nan
        bins = np.minimum(9, np.floor(p * 10.0).astype(int))
        ece = sum(
            ((bins == b).sum() / len(y_true)) * abs(y_true[bins == b].mean() - p[bins == b].mean())
            for b in range(10)
            if (bins == b).any()
        )
        return {
            "roc_auc": round(auc, 5) if math.isfinite(auc) else None,
            "accuracy_05": round(float(((p >= 0.5) == (y_true == 1)).mean()), 5),
            "logloss": round(float(log_loss(y_true, p, labels=[0, 1])), 5),
            "brier": round(float(brier_score_loss(y_true, p)), 5),
            "ece_10bin": round(float(ece), 5),
        }

    def gcomp_50m_did(predict_fn) -> dict:
        sub = df[df["dist_bin"].isin(POOLED_50M)].copy()
        if len(sub) == 0:
            sub = df.copy()
        means = {}
        for w in ("LMG", "AR"):
            for per in ("pre", "post"):
                scen = sub.copy()
                scen["weapon_group"] = w
                scen["period"] = per
                scen["gpd"] = f"{w}|{per}|" + scen["dist_bin"].astype(str)
                means[(w, per)] = float(predict_fn(scen).mean())
        did = 100.0 * ((means[("LMG", "post")] - means[("LMG", "pre")]) - (means[("AR", "post")] - means[("AR", "pre")]))
        return {"did_50m_plus_pp": round(did, 4)}

    results: dict = {}

    # 1. Main Logistic (36p, unregularized)
    ohe_main = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_tr = ohe_main.fit_transform(train[["gpd", *CONTROL]])
    X_te = ohe_main.transform(test[["gpd", *CONTROL]])
    lr_main = LogisticRegression(C=1e9, max_iter=500, solver="lbfgs").fit(X_tr, train["y_knock_10"])
    results["main_logistic_36p"] = {
        **eval_probs(test["y_knock_10"].to_numpy(), lr_main.predict_proba(X_te)[:, 1]),
        **gcomp_50m_did(lambda s: lr_main.predict_proba(ohe_main.transform(s[["gpd", *CONTROL]]))[:, 1]),
    }

    # 2. Extended Logistic M0b (+ pairwise covariate interactions)
    def add_pair_interactions(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame[["gpd", *CONTROL]].copy()
        out["dist_x_body"] = frame["dist_bin"].astype(str) + "|" + frame["body"].astype(str)
        out["dist_x_hp"] = frame["dist_bin"].astype(str) + "|" + frame["hp_bin"].astype(str)
        out["body_x_hp"] = frame["body"].astype(str) + "|" + frame["hp_bin"].astype(str)
        return out

    ohe_ext = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_tr_e = ohe_ext.fit_transform(add_pair_interactions(train))
    X_te_e = ohe_ext.transform(add_pair_interactions(test))
    lr_ext = LogisticRegression(C=1e9, max_iter=500, solver="lbfgs").fit(X_tr_e, train["y_knock_10"])
    results["extended_logistic_m0b"] = {
        **eval_probs(test["y_knock_10"].to_numpy(), lr_ext.predict_proba(X_te_e)[:, 1]),
        **gcomp_50m_did(lambda s: lr_ext.predict_proba(ohe_ext.transform(add_pair_interactions(s)))[:, 1]),
    }

    # 3. Unregularized HistGBT S-learner (pooled)
    s_cols = ["weapon_group", "period", "dist_bin", *CONTROL]
    ohe_s = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    Xs_tr = ohe_s.fit_transform(train[s_cols])
    Xs_te = ohe_s.transform(test[s_cols])
    hgbt_s = HistGradientBoostingClassifier(
        max_iter=100, max_depth=6, l2_regularization=0.0, random_state=42
    ).fit(Xs_tr, train["y_knock_10"])
    results["histgbt_s_learner"] = {
        **eval_probs(test["y_knock_10"].to_numpy(), hgbt_s.predict_proba(Xs_te)[:, 1]),
        **gcomp_50m_did(lambda s: hgbt_s.predict_proba(ohe_s.transform(s[s_cols]))[:, 1]),
    }

    # 4. Unregularized HistGBT 4-cell T-learner (separate model per weapon_group x period)
    t_cols = ["dist_bin", *CONTROL]
    ohe_t = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    ohe_t.fit(train[t_cols])
    t_models = {}
    for w in ("LMG", "AR"):
        for per in ("pre", "post"):
            cell_df = train[(train["weapon_group"] == w) & (train["period"] == per)]
            if len(cell_df) >= 2 and cell_df["y_knock_10"].nunique() == 2:
                t_models[(w, per)] = HistGradientBoostingClassifier(
                    max_iter=100, max_depth=6, l2_regularization=0.0, random_state=42
                ).fit(ohe_t.transform(cell_df[t_cols]), cell_df["y_knock_10"])

    if len(t_models) == 4:
        def predict_t(frame: pd.DataFrame) -> np.ndarray:
            preds = np.zeros(len(frame), dtype=float)
            for (w, per), mdl in t_models.items():
                mask = (frame["weapon_group"] == w) & (frame["period"] == per)
                if mask.any():
                    preds[mask.to_numpy()] = mdl.predict_proba(ohe_t.transform(frame.loc[mask, t_cols]))[:, 1]
            return preds

        results["histgbt_t_learner_4cell"] = {
            **eval_probs(test["y_knock_10"].to_numpy(), predict_t(test)),
            **gcomp_50m_did(predict_t),
        }

    # 5. 3-stage AUC information ablation (Stage 1: 7 binned cats -> Stage 2: +dist_m/hp0 -> Stage 3: +armor)
    ablation = {}
    ablation["stage1_binned_7cats_auc"] = results["histgbt_s_learner"]["roc_auc"]
    if {"dist_m", "hp0"}.issubset(df.columns):
        X2_tr = np.hstack([Xs_tr, train[["dist_m", "hp0"]].to_numpy(dtype=float)])
        X2_te = np.hstack([Xs_te, test[["dist_m", "hp0"]].to_numpy(dtype=float)])
        m2 = HistGradientBoostingClassifier(max_iter=100, max_depth=6, l2_regularization=0.0, random_state=42).fit(X2_tr, train["y_knock_10"])
        ablation["stage2_plus_continuous_dist_hp_auc"] = eval_probs(test["y_knock_10"].to_numpy(), m2.predict_proba(X2_te)[:, 1])["roc_auc"]
        if {"vest_lv", "helmet_lv"}.issubset(df.columns):
            X3_tr = np.hstack([X2_tr, train[["vest_lv", "helmet_lv"]].to_numpy(dtype=float)])
            X3_te = np.hstack([X2_te, test[["vest_lv", "helmet_lv"]].to_numpy(dtype=float)])
            m3 = HistGradientBoostingClassifier(max_iter=100, max_depth=6, l2_regularization=0.0, random_state=42).fit(X3_tr, train["y_knock_10"])
            ablation["stage3_plus_armor_auc"] = eval_probs(test["y_knock_10"].to_numpy(), m3.predict_proba(X3_te)[:, 1])["roc_auc"]

    payload = {"engine": "sklearn", "models": results, "auc_ablation": ablation}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "nonlinear_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


def run_spark_engine(input_path: Path, out_dir: Path) -> None:
    import time
    from pyspark.ml import Pipeline
    from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier
    from pyspark.ml.evaluation import BinaryClassificationEvaluator
    from pyspark.ml.feature import RFormula, StringIndexer, VectorAssembler
    from pyspark.ml.functions import vector_to_array
    from pyspark.sql import SparkSession, functions as F

    cat_cols = ["weapon_group", "period", "dist_bin", *CONTROL]
    cell = ["gpd", *CONTROL]

    spark = (
        SparkSession.builder.appName("pubg-model2-nonlinear-compare")
        .config("spark.sql.shuffle.partitions", "36")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    table = spark.read.parquet(str(input_path)).where("weapon_group IN ('LMG','AR')")
    rows = (
        table.select("match_id", "split_pooled", "weapon_group", "period", "dist_bin", *CONTROL, F.col("y_knock_10").cast("double").alias("label"))
        .withColumn("gpd", F.concat_ws("|", "weapon_group", "period", "dist_bin"))
        .cache()
    )
    train = rows.where("split_pooled='train'").cache()
    pop = rows.groupBy("dist_bin", *CONTROL).count().withColumnRenamed("count", "n").cache()

    idx_stages = [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="error") for c in cat_cols]
    asm = VectorAssembler(inputCols=[f"{c}_idx" for c in cat_cols], outputCol="tree_features")

    specs = [
        ("logistic_main_3way", Pipeline(stages=[RFormula(formula="label ~ gpd + body + hp_bin + map + match_type", featuresCol="features", labelCol="label_f", handleInvalid="error"), LogisticRegression(featuresCol="features", labelCol="label_f", maxIter=200, regParam=0.0, elasticNetParam=0.0, tol=1e-8)])),
        ("random_forest_cat", Pipeline(stages=[*idx_stages, asm, RandomForestClassifier(featuresCol="tree_features", labelCol="label", numTrees=100, maxDepth=10, minInstancesPerNode=50, maxBins=32, subsamplingRate=0.8, featureSubsetStrategy="sqrt", seed=42)])),
        ("gbt_cat", Pipeline(stages=[*idx_stages, asm, GBTClassifier(featuresCol="tree_features", labelCol="label", maxIter=60, maxDepth=6, stepSize=0.1, minInstancesPerNode=50, maxBins=32, subsamplingRate=0.8, seed=42)])),
    ]

    evaluator = BinaryClassificationEvaluator(rawPredictionCol="p", labelCol="label", metricName="areaUnderROC")
    summary = {}
    for key, pipe in specs:
        t0 = time.time()
        mdl = pipe.fit(train)
        scored_te = mdl.transform(rows.where("split_pooled='test'")).withColumn("p", vector_to_array("probability")[1])
        auc = float(evaluator.evaluate(scored_te))
        summary[key] = {"fit_sec": round(time.time() - t0, 2), "test_roc_auc": round(auc, 5)}

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "spark_compare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    spark.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Nonlinear S/T-learner comparison & 3-stage AUC ablation.")
    parser.add_argument("--engine", choices=["sklearn", "spark"], default="sklearn")
    parser.add_argument("--input", required=True, help="Combat dataset CSV or Parquet path")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    args = parser.parse_args()
    if args.engine == "spark":
        run_spark_engine(Path(args.input), Path(args.out_dir))
    else:
        run_sklearn_engine(Path(args.input), Path(args.out_dir))


if __name__ == "__main__":
    main()
