# Data Availability & PUBG Developer API Compliance

## 1. Why Raw & Row-Level Telemetry Data Are Not Redistributed Here

The empirical analysis in the paper uses official **PUBG: BATTLEGROUNDS** match and telemetry logs obtained through the [PUBG Developer Portal](https://developer.pubg.com) (`PUBG: BATTLEGROUNDS`, © KRAFTON, Inc.).

Under the **KRAFTON / PUBG Developer Portal Terms of Use**, developers may process API data in connection with their application or analysis, **but may not sell, lease, license, or otherwise distribute PUBG API data on a stand-alone basis or apart from their software product**. In addition, raw telemetry JSON logs contain player identifiers (`account.*`) and total **294.98 GB** uncompressed (`22.66 GB` gzipped across 10,116 matches; `531 MB` for the derived 786,354-row Snappy Parquet table).

To comply strictly with KRAFTON's Terms of Use and player privacy protections, **this public repository contains ZERO raw or row-level PUBG API match records**.

## 2. What Is Publicly Released in This Repository

All materials required to inspect the exact methodology, verify the published equations and aggregate tables, and execute the complete End-to-End pipeline on user-collected PUBG API telemetry are included:

1. **Complete End-to-End Pipeline Code (`src/`):**
   - `00_collect_pubg_telemetry.py`: Official PUBG Developer API collector (requires your own `PUBG_API_KEY`, enforces rate limits and `gzip` encoding).
   - `01_build_combat_dataset.py`: Streams raw `match.json.gz` + `telemetry.json.gz` archives and reproduces every cohort filter, 3D Unreal `cm -> m` distance calculation, 10-second `LogPlayerMakeGroggy` scan, armor state tracker, and deterministic match-ID SHA-256 `8:1:1` split.
   - `02_train_logistic_and_did.py`: Fits the unregularized 36-parameter main logistic model, computes covariate-standardized G-computation DiD and match-clustered Delta-method standard errors, and runs identification/robustness checks (pre-patch parallel trends, midpoint placebo, 10-fold match jackknife, weapon heterogeneity, and armor-controlled G-computation).
   - `03_nonlinear_and_auc_ablation.py`: Runs Apache Spark 3.5.9 (`Logistic`, `RF`, `GBT`) and scikit-learn (`M0b` 76-parameter extended logistic, unregularized `HistGBT` S-learner vs. 4-cell T-learner, and 3-stage AUC ablation).
   - `04_verify_paper_results.py`: Zero-dependency verifier confirming the exact Spark 3.5.9 36-parameter hand-check (`Case 1`: `z = -0.999663`, `p = 26.9008%`, diff `< 1e-10`), `Table 1`–`Table 7` integrity, and End-to-End execution of `01_build_combat_dataset.py` on fabricated test fixtures.
2. **Aggregated Statistical Outputs & Model Parameters (`data/`, `figures/`):**
   - Trained 36-parameter main logistic regression coefficients (`data/model2_coefficients_36.csv`)
   - 54-weapon PUBG telemetry class lookup (`data/weapon_catalog.csv`)
   - Aggregated publication tables (`data/Table1`–`Table7`) and figures (`figures/Fig1`–`Fig5.{png,svg}`)
3. **100% Synthetic Schema Fixture (`data/synthetic_fixture/`):**
   - Small, completely fabricated JSON.gz match/telemetry files (`account.syn_*` / `ai.syn_*`) constructed solely to verify code execution, filter exclusion rules, 3D distance conversion, 10-second knock labeling, armor tracking, and deterministic splitting without redistributing any real player data.

## 3. Reproducing on Live PUBG API Data & Contacting the Repository Owner

- **Official API 14-Day Retention Limit:** The official PUBG Developer API retains match telemetry for approximately **14 days**. Consequently, historical matches from the Update 43.1 observation window (Aug. 26–Sep. 25, 2026 UTC) can no longer be re-fetched directly from the live API. However, any researcher with an official PUBG Developer API key can collect a fresh symmetric pre/post window for a new balance patch using `src/00_collect_pubg_telemetry.py` and run `01 -> 02 -> 03` end-to-end under identical rules.
- **Academic Verification Inquiries:** For legitimate academic verification inquiries regarding the historical Update 43.1 cohort metadata or reproducibility checks, please contact the **repository owner** via GitHub Issues on this repository. Any sharing remains strictly subject to KRAFTON's PUBG Developer Portal Terms of Use and non-redistribution rules.

## 4. Attribution & Compliance Checklist for Downstream Users

If you run `src/00_collect_pubg_telemetry.py` with your own PUBG Developer API key, you must comply with the [PUBG Developer Portal Terms of Use](https://developer.pubg.com):
- Do **not** redistribute raw or row-level PUBG API data on a stand-alone basis.
- Do **not** attempt to estimate total PUBG player counts or per-platform player totals.
- Do **not** map Steam IDs to in-game player names or expose personal identifiers.
- Retain `PUBG: BATTLEGROUNDS` / `© KRAFTON, Inc.` attribution notices.
