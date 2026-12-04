# Empirical Evaluation of Weapon Balance Patch Effects in PUBG: BATTLEGROUNDS

End-to-end reproducibility code, trained 36-parameter model weights, aggregated publication tables, and vector figures for:

> **Empirical Evaluation of Weapon Balance Patch Effects in PUBG: BATTLEGROUNDS Using Public Telemetry Logs and Covariate-Controlled Difference-in-Differences**  
> *(공개 텔레메트리 로그와 조건 통제 이중차분 모형을 이용한 배틀그라운드 무기 밸런스 패치 효과 분석)*

---

## 1. Overview & Data Compliance

This study evaluates the **PUBG: BATTLEGROUNDS Update 43.1** light machine gun (LMG) balance patch (Sep. 10, 2026 UTC) over a symmetric 30-day Steam PC TPP Squad cohort (`10,116` matches; `443,849,540` raw telemetry events; `786,354` human PvP AR/LMG first valid gunfight hits across `9,817` matches).

- **Zero Raw API Data Redistribution:** In strict compliance with the **KRAFTON / PUBG Developer Portal Terms of Use** (which prohibit stand-alone redistribution of PUBG API data), this public repository does **not** include raw `.json.gz` telemetry archives (`294.98 GB` uncompressed) or row-level match datasets (`531 MB` Parquet). See [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md) for full details.
- **Full End-to-End Pipeline Provided:** Anyone with an official PUBG Developer API key can collect fresh telemetry via `src/00_collect_pubg_telemetry.py` and execute the complete pipeline (`01 -> 02 -> 03`) from raw `.json.gz` logs to 36-parameter logistic regression, G-computation DiD, cluster-robust inference, and S/T-learner comparison.
- **Immediate Zero-Dependency Verification:** Run `python src/04_verify_paper_results.py` using only the Python standard library to verify exact `Table 2` Spark 3.5.9 predictions (`< 1e-10`), `Table 1`–`Table 7` integrity, and full pipeline execution on 100% synthetic schema fixtures (`data/synthetic_fixture/`).
- **Data Access Inquiries:** For academic verification inquiries regarding historical Update 43.1 study artifacts, please contact the **repository owner** via GitHub Issues.

---

## 2. Repository Structure

```text
.
├── README.md                                          # Project overview & reproduction guide
├── DATA_AVAILABILITY.md                               # KRAFTON PUBG API ToS compliance & access policy
├── LICENSE                                            # MIT License (code only; KRAFTON trademark notice)
├── requirements.txt                                   # Python dependencies for 02 & 03 (00, 01, 04 use stdlib only)
├── data/
│   ├── weapon_catalog.csv                             # 54-weapon PUBG telemetry damageCauserName -> class map
│   ├── model2_coefficients_36.csv                     # Full-precision 36-parameter main logistic coefficients
│   ├── Table1_related_work_comparison.csv             # Paper Table 1 (aggregated)
│   ├── Table2_raw_to_model_case_trace.csv             # Paper Table 2 (illustrative hand-check values)
│   ├── Table3_split_and_model_config.csv              # Paper Table 3 (split & model configuration)
│   ├── Table4_adoption_and_opportunities.csv          # Paper Table 4 (adoption & engagement volume)
│   ├── Table5_gcomp_did_identification_sensitivity.csv # Paper Table 5 (G-comp DiD & robustness)
│   ├── Table6_model_comparison_and_auc_ablation.csv   # Paper Table 6 (S/T-learner & 3-stage AUC ablation)
│   ├── Table7_developer_intent_verdict.csv            # Paper Table 7 (patch intent verification)
│   └── synthetic_fixture/                             # 100% fabricated JSON.gz fixtures (zero real player data)
│       ├── match_syn_pre_001.json.gz
│       ├── telemetry_syn_pre_001.json.gz
│       ├── match_syn_post_001.json.gz
│       └── telemetry_syn_post_001.json.gz
├── figures/
│   ├── Fig1_pipeline_and_case_trace.{png,svg}         # Paper Fig. 1 (300 DPI PNG + vector SVG)
│   ├── Fig2_adoption_and_opportunities.{png,svg}      # Paper Fig. 2
│   ├── Fig3_daily_trends_and_placebo.{png,svg}        # Paper Fig. 3
│   ├── Fig4_weapon_het_and_armor_did.{png,svg}        # Paper Fig. 4
│   └── Fig5_st_learner_and_calibration.{png,svg}      # Paper Fig. 5
└── src/
    ├── 00_collect_pubg_telemetry.py                   # Official PUBG Developer API collector (user's own key)
    ├── 01_build_combat_dataset.py                     # Raw JSON.gz -> combat first-hit dataset (3D cm->m, 10s scan, armor, 8:1:1 split)
    ├── 02_train_logistic_and_did.py                   # 36p Logistic + G-comp DiD + cluster Delta SE + robustness suite
    ├── 03_nonlinear_and_auc_ablation.py               # Spark (LR/RF/GBT) + sklearn (M0b, HistGBT S/T-learner, 3-stage AUC)
    └── 04_verify_paper_results.py                     # Zero-dependency quick verifier (Table 2 + Table 1-7 + synthetic E2E test)
```

---

## 3. Quick Start: Zero-Dependency Verification (`< 1 sec`)

```bash
python src/04_verify_paper_results.py
```

This runs with **Python 3.10+ standard library only** and verifies:
1. **Exact Spark 3.5.9 36-parameter hand-check (`Table 2`):**
   - Case 1 (Erangel Competitive RPD `60.912 m`, Torso, HP 100): `z = -0.999663`, `P = 26.9008%` (`|diff| < 1e-10` vs. Spark 3.5.9).
   - Case 1 HeadShot counterfactual: `P = 34.88%` (`OR = 1.4553`).
   - Cases 2–3 exact probability verification (`31.63%`, `28.63%`).
2. **Publication Table Integrity (`Table 1`–`Table 7`):** Cross-checks schema and key headline metrics across all 7 CSV tables.
3. **End-to-End Synthetic Pipeline Verification:** Executes `src/01_build_combat_dataset.py` on `data/synthetic_fixture/` and asserts exact 3D Euclidean `cm -> m` conversion (`60.912 m`), exclusion filters (AI bot, teamkill, already-groggy victim, zero damage, crossbow), 10-second `LogPlayerMakeGroggy` labeling (`Y=1` vs. `Y=0`), armor state tracking, and deterministic match-ID SHA-256 `8:1:1` split assignment.

---

## 4. Full End-to-End Pipeline (Using Your Own PUBG Developer API Key)

Install dependencies (only needed for modeling steps `02` and `03`):

```bash
pip install -r requirements.txt
```

### Step 0 — Collect Match & Telemetry Archives via Official PUBG API
Obtain a personal API key from the [PUBG Developer Portal](https://developer.pubg.com) and collect Steam PC Squad match/telemetry pairs (respecting official rate limits and the 14-day retention window):

```bash
export PUBG_API_KEY="your_official_pubg_api_key"
python src/00_collect_pubg_telemetry.py --shard steam --out ./raw_telemetry --max-matches 200
```

### Step 1 — Build First-Hit Combat Dataset from Raw `.json.gz`
Streams `match_*.json.gz` and `telemetry_*.json.gz` to produce the exact modeling table (valid human PvP `Damage_Gun` hits, 3D `cm -> m` distance, 10-second knock label, armor levels, match-ID SHA-256 `8:1:1` split):

```bash
python src/01_build_combat_dataset.py \
  --raw-dir ./raw_telemetry \
  --catalog data/weapon_catalog.csv \
  --out ./derived_data/combat_first_hits.csv \
  --patch-date 2026-09-10 \
  --window-days 15 \
  --regap-s 0
```

### Step 2 — Fit 36-Parameter Logistic Model, G-Computation DiD & Robustness Suite
Fits the unregularized 36-parameter main logistic model, computes covariate-standardized G-computation DiD with match-clustered Delta-method SE, and runs identification/robustness checks:

```bash
python src/02_train_logistic_and_did.py \
  --input ./derived_data/combat_first_hits.csv \
  --out-dir ./outputs/model2 \
  --full-robustness
```

### Step 3 — Nonlinear S/T-Learner Comparison & 3-Stage AUC Ablation
- **Python / scikit-learn mode** (`M0b` 76-parameter extended logistic, unregularized `HistGBT` S-learner vs. 4-cell T-learner, and 3-stage AUC feature-addition ablation):
  ```bash
  python src/03_nonlinear_and_auc_ablation.py --engine sklearn \
    --input ./derived_data/combat_first_hits.csv \
    --out-dir ./outputs/nonlinear_sklearn
  ```
- **Apache Spark 3.5.9 mode** (exact full-scale comparison of Main Logistic vs. Random Forest `100 trees / depth 10` vs. GBT `60 iter / depth 6` on the identical `8:1:1` split):
  ```bash
  spark-submit src/03_nonlinear_and_auc_ablation.py --engine spark \
    --input /path/to/model2_train_table_parquet \
    --out-dir ./outputs/nonlinear_spark
  ```

---

## 5. Summary of Published Empirical Results (Update 43.1, `N = 786,354`)

| Model (Same 786,354 rows, 8:1:1 match split) | Test AUC | Acc. (0.5) | Log-Loss | ECE | 50–100 m DiD | 100–200 m DiD | 50 m+ DiD |
|---|---:|---:|---:|---:|---:|---:|---:|
| Main Logistic (36p, unregularized) | 0.6429 | 61.89% | 0.6395 | 0.0113 | **-2.43 pp** | **-3.66 pp** | **-2.73 pp** |
| Extended Logistic `M0b` (76p, unregularized) | 0.6483 | 62.07% | 0.6362 | 0.0046 | -2.30 pp | -3.40 pp | -2.56 pp |
| Random Forest (100 trees, depth 10, S-learner) | 0.6484 | 62.02% | 0.6391 | 0.0132 | -0.17 pp | -0.40 pp | -0.23 pp |
| Basic GBDT (60 iter, depth 6, S-learner) | 0.6486 | 62.08% | 0.6361 | 0.0035 | -1.48 pp | -2.94 pp | -1.81 pp |
| Unregularized HistGBT (S-learner) | 0.6493 | 62.13% | 0.6358 | 0.0036 | -1.89 pp | -3.21 pp | -2.16 pp |
| Unregularized HistGBT (4-cell T-learner) | 0.6481 | 62.01% | 0.6365 | 0.0034 | **-2.56 pp** | **-3.63 pp** | **-2.80 pp** |

---

## 6. Attribution

PUBG: BATTLEGROUNDS and its official Developer API telemetry schema are © KRAFTON, Inc. This repository is an independent academic research implementation and is not affiliated with or endorsed by KRAFTON, Inc.
