# GENERATIVE AURORA V2 — Figure data sources

Generator version: `3.1-v2-output-driven`
Project root: repository root (folder containing `1_config.py`)
Run: `main_small`; evaluation target: `test`; scenario seed: `0`; scenario row index: `0`

This manifest records the source artifact paths, field names, producer scripts, and exact row-selection rules for each generated figure.
The generator is a visualizer only. It does not train, forecast, recalibrate, or recompute evaluation metrics.

## Figure 01

**Purpose:** Shows the recorded optimisation history of the five independent main_small training seeds.

**Source paths:**
- `Results/training/main_small_seeds.csv`
- `Checkpoints/main_small/seed0/train_log.csv`
- `Checkpoints/main_small/seed1/train_log.csv`
- `Checkpoints/main_small/seed2/train_log.csv`
- `Checkpoints/main_small/seed3/train_log.csv`
- `Checkpoints/main_small/seed4/train_log.csv`

**Fields / columns:** train_log.csv: epoch, train_loss, val_loss, val_crps; main_small_seeds.csv: seed, best_epoch, best_val_crps

**V2 producer:** `6_train.py (training logs and seed summary)`

**Selection:** run=main_small; seeds=0,1,2,3,4; all rows in each saved train_log.csv.

**Data handling:** Recorded series are plotted per seed. The star marker uses the already-saved best_epoch and best_val_crps. No averaging or smoothing is applied.

## Figure 02

**Purpose:** Shows the individual scenario trajectories generated and saved by V2 for one selected test sample, together with its observed target.

**Source paths:**
- `Results/scenarios/main_small/seed0_test.npz`
- `4_build_dataset.py`
- `7_calibrate.py`

**Fields / columns:** NPZ arrays: S[row_index, scenario, horizon], y[row_index, horizon], m_y[row_index, horizon], date, site_id, region, regime_true, regime_proxy

**V2 producer:** `7_calibrate.py (scenario file); 4_build_dataset.py (target hours and mask convention)`

**Selection:** run=main_small; seed=0; split=test; explicit row_index=0. No sample is selected by a statistical ranking rule.

**Data handling:** All saved S trajectories are drawn at active forecast hours using the same sun/output mask as 7_calibrate.py: (S.max(axis=1) > 0) OR (m_y > 0). The observed y is displayed only where m_y is valid. No median, quantile, interval, rescaling, or GHI conversion is calculated.

## Figure 03

**Purpose:** Shows forecast CRPS of GenerativeAURORA and CLIM by previous-day regime proxy, plus the V2-precomputed CRPSS versus CLIM for GenerativeAURORA.

**Source paths:**
- `Results/evaluation/main_small_test_metrics.csv`
- `8_evaluate.py`

**Fields / columns:** seed, group, model, n_days, crps_kc, crpss_vs_CLIM

**V2 producer:** `8_evaluate.py`

**Selection:** Groups proxy=Clear/Cloudy/Overcast; panel A models GenerativeAURORA and CLIM; panel B model GenerativeAURORA; all saved seeds.

**Data handling:** Each dot is one stored seed-level row. CRPSS is read from the precomputed crpss_vs_CLIM column. PERS remains in the evaluation report but is omitted from this focused probabilistic skill plot. No average or score is recalculated.

## Figure 04

**Purpose:** Displays the rank/PIT histogram frequencies and reliability index that the V2 evaluation report already recorded for GenerativeAURORA and CLIM.

**Source paths:**
- `Results/evaluation/main_small_test_evaluation_report.txt`
- `8_evaluate.py`

**Fields / columns:** Text report: seed header; 10 rank/PIT bin frequencies; RI reliability index

**V2 producer:** `8_evaluate.py (pit_hist and evaluation report writer)`

**Selection:** All PIT entries for main_small seeds 0–4 and models GenerativeAURORA/CLIM in the selected target report.

**Data handling:** The ten frequencies and RI are parsed from the saved report and plotted as written. The generator does not recalculate PIT/rank values or the reliability index.

## Figure 05

**Purpose:** Shows the precomputed calibration coverage, confidence limits, interval width, and interval score from the five saved seed-level calibration reports.

**Source paths:**
- `Results/calibration/main_small_seed0_test_calibration.csv`
- `Results/calibration/main_small_seed1_test_calibration.csv`
- `Results/calibration/main_small_seed2_test_calibration.csv`
- `Results/calibration/main_small_seed3_test_calibration.csv`
- `Results/calibration/main_small_seed4_test_calibration.csv`
- `7_calibrate.py`

**Fields / columns:** seed, level, method, group, n_days, coverage, cov_ci_lo, cov_ci_hi, width_kc, interval_score

**V2 producer:** `7_calibrate.py`

**Selection:** level=0.90; panel A/C/D group=all across saved methods; panel B method=mondrian and group=regime=Clear/Cloudy/Overcast; seeds 0–4.

**Data handling:** Values and confidence limits are plotted directly from CSV. The regime groups are realised-regime diagnostic groups written by 7_calibrate.py; Mondrian q itself is fitted using regime_proxy in the calibration split.

## Figure 06

**Purpose:** Compares the saved five-seed baseline summary for GenerativeAURORA V2 and four baseline models, with the Holm-adjusted significance results from final testing.

**Source paths:**
- `Results/baselines/comparison_test.csv`
- `Results/final/significance_test.csv`
- `9_baselines.py`
- `11_final_test.py`

**Fields / columns:** comparison_test.csv: model, CRPS k_c (stored mean+/-std string), energy, variogram, raw cov90, cal cov90, Overcast cov; significance_test.csv: comparison, metric, p_holm, verdict_holm

**V2 producer:** `9_baselines.py (comparison summary); 11_final_test.py (significance tests)`

**Selection:** Rows for main_small, base_lstmqr, base_transqr, base_cvae, base_mcdrop; significance rows for CRPS, energy, variogram.

**Data handling:** CRPS mean and std are parsed from the stored text field; energy, variogram, coverage and Holm p-values are read directly. No metric, standard deviation, p-value, or test is recalculated.

## Figure 07

**Purpose:** Displays the saved region-by-region CRPS in k_c for the in-domain, local-climatology, and zero-shot spatial settings.

**Source paths:**
- `Results/spatial/spatial_test_bc24_scored.csv`
- `10_spatial_holdout.py`
- `Results/spatial/spatial_test_bc24_report.txt`

**Fields / columns:** region, seed, model, setting, crps_kc

**V2 producer:** `10_spatial_holdout.py`

**Selection:** Seven held-out regions; all stored seeds (0–2); indomain=GenerativeAURORA indomain + CLIM; local=GenerativeAURORA/TransformerQR local + CLIM; zeroshot=GenerativeAURORA/TransformerQR zeroshot + CLIM.

**Data handling:** Each point is one saved region/model/setting/seed CRPS. No mean over seeds or regions is calculated. Definitions of indomain/local/zeroshot follow the saved spatial report.

## Reproduction notes

- `Figure_02` uses one explicitly numbered row from the selected scenario NPZ. The script also exports `SCENARIO_SAMPLE_INDEX_*.csv`; the index list is metadata only and does not rank or select samples.
- `Figure_04` parses the already-saved ten-bin PIT frequencies and reliability index from the evaluation report. It does not call the V2 PIT routine.
- `Figure_05` plots the saved coverage and confidence limits, width, and interval score from the per-seed calibration CSV files.
- `Figure_06` parses the saved CRPS mean±standard-deviation text and reads the other comparison/statistical fields directly from the V2 summary CSVs.
- `Figure_07` plots seed-level rows from the scored spatial CSV without aggregation.
- PNG files are exported at 300 dpi and PDF files are also produced.
