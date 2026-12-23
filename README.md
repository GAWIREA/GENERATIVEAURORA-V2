# GenerativeAURORA V2

**Probabilistic day-ahead solar irradiance forecasting for 27 locations across Indonesia using conditional diffusion and conformal interval calibration.**

GenerativeAURORA V2 is a research codebase for producing multiple plausible next-day solar-irradiance trajectories rather than a single deterministic forecast. It uses information available up to the previous day, recent irradiance history, site geography and climatology, and deterministic solar geometry for the forecast day. A conditional diffusion model generates an ensemble of clear-sky-index trajectories; a separate conformal-calibration stage adjusts prediction intervals using a held-out calibration split.

> **Research and reproducibility note**  
> This repository contains the V2 source code, the raw NSRDB Himawari CSV data used by the project, processed dataset artifacts, experiment metadata, and selected evaluation outputs. Large trained checkpoint weights (`.pt`) and generated scenario archives are maintained in a separate Google Drive folder so collaborators can access the complete experiment artifacts without making the Git repository unnecessarily large. The Drive location and access notes are documented in [Section 10](#10-repository-contents-and-generated-artifacts). For an exact reproduction, use the checkpoint/scenario files that match the run name, seed, split, and code version.

---

## Table of contents

Use this index to jump directly to the part of the project you need. The descriptions indicate what each section explains.

### Project at a glance
1. [Project overview](#1-project-overview) — research objective, day-ahead forecasting task, target variable (`k_c`), and headline dataset configuration.
2. [End-to-end workflow](#2-end-to-end-workflow) — how configuration, data preparation, modeling, calibration, and evaluation connect.
3. [Main scripts](#3-main-scripts) — the role and expected outputs of each numbered Python script.

### Data and model
4. [Data source, locations, and time splits](#4-data-source-locations-and-time-splits) — NSRDB Himawari data, the 27 Indonesian sites, and the main and alternative temporal protocols.
   - [Data source and geographic coverage](#41-data-source-and-geographic-coverage)
   - [Main temporal protocol](#42-main-temporal-protocol)
   - [Alternative robustness protocol](#43-alternative-robustness-protocol)
5. [How one training sample is constructed](#5-how-one-training-sample-is-constructed) — what a site-day sample contains and how inputs, targets, and validity masks are organized.
   - [Model input and target arrays](#51-model-input-and-target-arrays)
   - [Feature groups](#52-feature-groups)
   - [Quality masks and sky-regime labels](#53-quality-masks-and-sky-regime-labels)
6. [Model architecture](#6-model-architecture) — the conditional diffusion model, its encoders, U-Net denoiser, and the primary `main_small` configuration.
   - [Conditioning encoders](#61-conditioning-encoders)
   - [Conditional 1D U-Net denoiser](#62-conditional-1d-u-net-denoiser)
   - [Primary final model configuration](#63-primary-final-model-configuration)
7. [Training and model selection](#7-training-and-model-selection) — optimization, validation-based checkpoint selection, seeds, EMA, and hyperparameter tuning.

### Forecast outputs and research evaluation
8. [Scenario generation and conformal calibration](#8-scenario-generation-and-conformal-calibration) — how scenario ensembles and calibrated prediction intervals are produced.
9. [Evaluation and baseline comparisons](#9-evaluation-and-baseline-comparisons) — forecast metrics, comparator models, spatial generalization, statistical testing, and the recorded primary-test results.
   - [Metrics](#91-metrics)
   - [Baseline models](#92-baseline-models)
   - [Spatial generalization](#93-spatial-generalization)
   - [Statistical testing](#94-statistical-testing)
   - [Primary temporal-test snapshot](#95-snapshot-of-the-primary-final-temporal-test)
10. [Repository contents and generated artifacts](#10-repository-contents-and-generated-artifacts) — what is committed to GitHub and what is stored separately in Google Drive.
   - [Files included in Git](#101-files-included-in-this-repository)
   - [Large artifacts stored in Google Drive](#102-large-artifacts-stored-in-google-drive)
   - [How Git and Google Drive work together](#103-using-the-repository-and-drive-archive-together)

### Getting started and reproducibility
11. [Installation and environment setup](#11-installation-and-environment-setup) — creating a local Python environment, installing dependencies, and configuring NSRDB credentials.
12. [Running the pipeline](#12-running-the-pipeline) — example PowerShell commands and safeguards before rerunning experiments.
13. [Reproducibility checklist](#13-reproducibility-checklist) — checks to complete before generating or reporting new results.
14. [Citation, data acknowledgement, and permissions](#14-citation-data-acknowledgement-and-permissions) — how to reference the work and NSRDB data, plus current reuse restrictions.
15. [Suggested reading order](#15-suggested-reading-order) — a practical path for new collaborators who want to understand the codebase before running it.

---

## 1. Project overview

Solar irradiance changes throughout the day and is affected by atmospheric conditions, cloud variability, seasonal patterns, and location. A single forecast value does not describe the range of plausible outcomes. GenerativeAURORA addresses this uncertainty by generating an ensemble of 16-position daytime trajectories for each site-day sample.

The V2 experiment is designed as a **day-ahead** forecasting task:

- **Forecast origin:** information available through day `D-1`.
- **Forecast target:** the daytime clear-sky index (`k_c`) trajectory for day `D`.
- **Forecast output:** multiple plausible `k_c` trajectories, which can be converted to physical GHI using the target day's clear-sky GHI.
- **Uncertainty assessment:** probabilistic scores and calibrated prediction intervals.

The target is not raw GHI directly. It is the clear-sky index:

\[
k_c = \frac{GHI}{GHI_{clear-sky}}
\]

For reporting in physical irradiance units:

\[
GHI_{forecast} = k_{c,forecast} \times GHI_{clear-sky}
\]

Using `k_c` normalizes part of the variation associated with solar position and clear-sky irradiance, making daily patterns more comparable across locations. It does not remove all weather or location effects.

### At a glance

| Item | V2 configuration / recorded dataset |
|---|---|
| Data source | NSRDB Himawari PSM v3 |
| Study period | 2016–2020 |
| Study locations | 27 sites in Indonesia |
| Geographic coverage | 7 regions: Sumatra, Java, Kalimantan, Sulawesi, Nusa Tenggara, Maluku, Papua |
| QC dataset | 1,183,896 hourly rows across 27 sites |
| Model samples | 49,189 site-day samples |
| Forecast sequence | 16 hourly positions per target day |
| Primary model | `main_small` |
| Primary final configuration | `base_ch=24`, cosine diffusion schedule, 5 random seeds |
| Primary temporal test | 2020, kept separate from model selection and calibration |

The counts above describe the dataset and experiment artifacts included in the V2 research record; they are not a promise that a fresh download will produce identical records unless the data product, versions, settings, and QC procedure are reproduced.

---

## 2. End-to-end workflow

The main pipeline is organized as a sequence of reproducible stages:

```mermaid
flowchart TD
    A[1. Configure study and experiment] --> B[2. Download NSRDB Himawari data]
    B --> C[3. Quality control and QC report]
    C --> D[4. Build site-day samples and data splits]
    D --> E[5. Define conditional diffusion model]
    E --> F[6. Train and select checkpoints]
    F --> G[7. Generate scenarios and calibrate intervals]
    G --> H[8. Evaluate probabilistic forecasts]
    H --> I[9. Compare baseline models]
    I --> J[10. Test spatial generalization]
    J --> K[11. Run the frozen final test and statistical analysis]
```

The order matters. Data preparation defines what the model is allowed to know at forecast time; training uses the training and validation partitions; conformal calibration uses its own calibration partition; and the final test is reserved for reporting performance after the protocol is frozen.

---

## 3. Main scripts

Use the exact filenames in the repository. The numeric prefixes show the intended workflow order, but GitHub may display `10_`–`13_` before `1_` because it sorts filenames alphabetically. This display order does not change the intended execution order.

| Stage | Script | Purpose | Main outputs / role |
|---:|---|---|---|
| 1 | `1_config.py` | Central configuration for study sites, regions, years, paths, data splits, seeds, and experiment settings. | Shared configuration and site registry. |
| 2 | `2_download_himawari.py` | Downloads NSRDB Himawari PSM v3 data for the configured locations and years; records download information. | Raw site/year CSV files under `Dataset/raw/himawari/` and download metadata. The raw files used for the committed experiment are already included in this repository. |
| 3 | `3_quality_control.py` | Checks time coverage and physical/data-quality conditions, identifies invalid or filled observations, and summarizes QC results. | `himawari_qc.parquet`, QC summary, and QC report. |
| 4 | `4_build_dataset.py` | Converts the QC data into site-day samples and creates the model inputs, targets, masks, and train/validation/calibration/test partitions. | `aurora_dataset.npz` and `aurora_dataset.json`. |
| 5 | `5_model.py` | Defines the V2 conditional diffusion architecture and its encoders and denoising U-Net. | Model definition; this script does not train the model. |
| 6 | `6_train.py` | Trains the model, evaluates candidate checkpoints using validation CRPS, supports validation-only Optuna tuning, and saves run metadata and logs. | Model checkpoints, training logs, seed summaries, and tuning records. |
| 7 | `7_calibrate.py` | Generates calibration/test scenario ensembles, estimates point-mass and conformal calibration adjustments from the calibration split, and evaluates calibrated intervals. | Scenario files, calibration quantiles, coverage/width tables, and reports. |
| 8 | `8_evaluate.py` | Evaluates generated scenarios and compares them with reference forecasts such as climatology and persistence. | Evaluation metrics and reports by run, seed, and relevant groups. |
| 9 | `9_baselines.py` | Trains/evaluates the baseline forecasting models under the experiment's comparison procedure. | Baseline checkpoints/logs and comparison tables. |
| 10 | `10_spatial_holdout.py` | Runs leave-one-region-out experiments to examine performance in regions withheld from training. | Spatial raw/scored results and regional reports. |
| 11 | `11_final_test.py` | Applies the frozen final protocol, summarizes final results, and runs the specified statistical comparisons and robustness analysis. | `Results/final/final_test_report.txt`, frozen protocol, and significance results. |
| 12 | `12_compare_configs.py` | Checks whether selected trained configurations differ only in the setting being compared. | Configuration-comparison checks. |
| 13 | `13_fix_dataset_metadata.py` | One-off metadata-label correction/check for the processed dataset; it is not a normal training stage. | Metadata consistency check/update. |

`12_compare_configs.py` and `13_fix_dataset_metadata.py` are supporting/maintenance utilities rather than additional model-training stages. The dataset metadata correction documented for this V2 snapshot has already been applied. Do not run a one-off maintenance script without first checking what it changes.

---

## 4. Data source, locations, and time splits

### 4.1 Data source and geographic coverage

V2 uses hourly solar and meteorological observations from the **National Solar Radiation Database (NSRDB), Himawari PSM v3**, for the 2016–2020 study period.

The QC and dataset reports record 27 sites distributed across seven Indonesian regions. The raw site/year CSV files used for this V2 dataset are committed under `Dataset/raw/himawari/`, allowing collaborators to inspect the original downloaded inputs and run the quality-control stage without downloading the same archive again:

| Region | Number of sites |
|---|---:|
| Sumatra | 4 |
| Java | 4 |
| Kalimantan | 4 |
| Sulawesi | 4 |
| Nusa Tenggara | 4 |
| Maluku | 3 |
| Papua | 4 |
| **Total** | **27** |

The recorded QC output contains 1,183,896 rows across the 27 sites. The dataset builder produced 49,189 site-day samples. The QC report also records 135 successful site-year combinations out of 135 expected combinations.

Data source: [National Solar Radiation Database (NSRDB)](https://nsrdb.nrel.gov/).

### 4.2 Main temporal protocol

The primary experiment separates training, validation, calibration, and test data. Validation is used for model selection and tuning; calibration is used to estimate interval adjustments; test is reserved for final evaluation.

| Partition | Period / role | Recorded site-day samples |
|---|---|---:|
| Train | 2016–2018; model fitting | 29,470 |
| Validation | Held-out portion of 2019; checkpoint selection and tuning | 4,933 |
| Calibration (`cal`) | Separate held-out portion of 2019; conformal calibration | 4,905 |
| Test | 2020; final temporal evaluation | 9,881 |
| **Total** | | **49,189** |

The 2020 test split was opened for the frozen final evaluation. Do not use it to select a model, tune hyperparameters, change thresholds, or fit calibration parameters. The protocol and selected primary model are recorded in `Results/final/frozen_protocol.json`.

### 4.3 Alternative robustness protocol

The dataset also records an alternative temporal setup used for a robustness/sensitivity experiment:

- Training period: 2016–2017.
- Validation and calibration: separate portions of 2018.
- Test period: 2019.

This alternative experiment is distinct from the primary 2016–2018 training / 2019 calibration / 2020 test protocol. Do not mix results from the two protocols in one table without labeling the protocol used.

---

## 5. How one training sample is constructed

One sample represents one **site-day**. V2 keeps information in separate arrays according to when it is available and what role it plays in the forecast. The model does not receive the actual weather or actual sky regime of the target day as an input.

### 5.1 Model input and target arrays

| Array | Shape per sample | Meaning |
|---|---:|---|
| `x_past` | `16 × 15` | Previous-day hourly observations and quality/validity indicators. |
| `x_hist` | `7` | Daily mean `k_c` history from the previous seven days (`D-7` to `D-1`). |
| `m_hist` | `7` | Availability mask for the seven-day history. |
| `x_future` | `16 × 6` | Deterministic solar geometry for the target day's 16 time positions. |
| `x_static` | `15` | Site coordinates, elevation, and 12 monthly climatology values. |
| `y` | `16` | Target-day `k_c` trajectory. |
| `m_y` | `16` | Validity mask for target positions; invalid positions are ignored by loss/metrics. |

The full processed dataset records these shapes:

```text
x_past   : (49189, 16, 15)
x_hist   : (49189, 7)
x_future : (49189, 16, 6)
x_static : (49189, 15)
y        : (49189, 16)
m_y      : (49189, 16)
```

### 5.2 Feature groups

**Previous-day observations (`x_past`)** include:

- Clear-sky index (`k_c`), GHI, DNI, and DHI.
- Solar-zenith cosine.
- Past-observation validity and filled-observation indicators.
- Temperature, relative humidity, dew point, pressure, and wind speed.
- Precipitable water, aerosol optical depth (AOD), and surface albedo.

**Seven-day history (`x_hist` and `m_hist`)** contains daily mean `k_c` values and flags indicating whether each historical day is available. A small number of missing history values are filled using the training mean and remain identified by the mask.

**Future solar geometry (`x_future`)** contains deterministic quantities that can be calculated for the target day without knowing its future weather:

- `cos_zenith` and `sun_up`.
- Sine and cosine of hour angle.
- Sine and cosine of day-of-year.

**Site and climatology (`x_static`)** contains latitude, longitude, elevation, and 12 monthly climatological `k_c` values. The model uses these physical/site descriptors rather than a learned site-ID embedding. This design supports explicit tests on sites or regions not represented in the model's training data.

### 5.3 Quality masks and sky-regime labels

Not every one of the 16 target positions is a valid irradiance observation. Night-time positions and observations excluded by the QC/solar-position rules are masked. In the recorded dataset, an average of 10.9 target hours per sample are valid; the number ranges from 6 to 12. Approximately 31.9% of the 16 positions are masked and are ignored by the loss and evaluation metrics. Target hours with NSRDB fill flags `[1, 2, 4, 5]` are excluded according to the dataset-building procedure.

The dataset report defines realized sky regimes from the daily mean `k_c` on the target day:

| Realized daily mean `k_c` | Regime |
|---|---|
| `k_c >= 0.85` | Clear |
| `0.40 < k_c < 0.85` | Cloudy |
| `k_c <= 0.40` | Overcast |

The realized target-day regime is an evaluation/diagnostic label, not an input available at day-ahead forecast time. The primary Mondrian calibration groups use a **previous-day regime proxy** so that calibration does not depend on knowing the target day's realized regime in advance.

Cloud-type satellite features are available in the source data but are disabled as model inputs in this V2 configuration (`USE_CLOUD_FEATURES=False`) following the documented investigation of a cloud-classification shift. The model therefore does not receive target-day cloud labels as a shortcut.

---

## 6. Model architecture

V2 uses a **conditional denoising diffusion model with a one-dimensional U-Net**. Its main architectural change is that the information used for forecasting is separated into several encoders instead of being compressed into one undifferentiated context vector.

### 6.1 Conditioning encoders

1. **PastEncoder — previous-day hourly context.** Receives the `16 × 15` `x_past` sequence. Two Conv1D layers extract local temporal patterns, followed by a GRU. It returns per-time-step encoded features as well as a global summary, preserving both the hourly sequence and an overall representation of the previous day.
2. **HistEncoder — seven-day history.** Processes the seven historical `k_c` values together with their availability mask through an MLP. It provides recent multi-day context beyond the previous day alone.
3. **GeoEncoder — site geography and climatology.** Processes the 15 static features: latitude, longitude, elevation, and 12 monthly climatology values. It represents the physical/location context without a site-ID embedding.
4. **Condition fusion.** Combines the global past, history, and geography representations into a condition vector used by the denoising network.
5. **Diffusion-step embedding.** Encodes the current noise/diffusion timestep so the denoiser knows which denoising stage it is solving.

### 6.2 Conditional 1D U-Net denoiser

The denoising network operates on a noisy 16-position target trajectory. It uses a multi-level 1D U-Net with:

- Three temporal resolutions (16, 8, and 4 positions in the primary configuration).
- Residual blocks conditioned through **FiLM** (feature-wise linear modulation), which uses the condition vector to scale and shift intermediate activations.
- Self-attention at the bottleneck to connect information across time positions.
- U-Net skip connections to transfer features from encoder levels to matching decoder levels.
- Previous-day sequence and future solar-geometry information supplied as time-aligned features.

The denoiser learns to predict the noise added to the target `k_c` trajectory. During generation, reverse diffusion starts from noise and repeatedly denoises it to produce one plausible trajectory. Repeating the process with different initial noise produces an ensemble of scenarios.

### 6.3 Primary final model configuration

The frozen V2 protocol identifies `main_small` as the primary model for final reporting.

| Setting | Primary final configuration |
|---|---:|
| Run name | `main_small` |
| U-Net `base_ch` | `24` |
| U-Net channel widths | `24 → 48 → 96` |
| Trainable parameters | `1,235,369` (about 1.24 million) |
| Diffusion noise schedule | Cosine |
| Diffusion training steps (`T`) | `500` |
| Final DDIM sampling steps | `50` |
| Scenarios per site-day in final calibration/evaluation | `100` |
| Independent training seeds | `0, 1, 2, 3, 4` |

**Important distinction:** `T=500` describes the diffusion noise levels used by the model. It does not mean that final scenario generation performs 500 denoiser calls. The final evaluation uses 50 selected DDIM sampling steps.

The default architecture values in a source file, the best Optuna trial, and the frozen primary model are not necessarily the same configuration. For reproducing the reported final results, follow `Results/final/frozen_protocol.json` and the saved run metadata for `main_small`, rather than assuming that a default value in `5_model.py` is the final experiment setting.

---

## 7. Training and model selection

`6_train.py` trains the diffusion model using the training partition. Validation data are used for checkpoint selection and hyperparameter tuning. The calibration and test partitions are kept separate from model fitting and model selection.

The training implementation includes:

- AdamW optimization.
- Learning-rate warm-up followed by cosine decay.
- Gradient clipping.
- Exponential moving average (EMA) of model weights; the EMA weights are used for evaluation/checkpointing as configured by the script.
- Validation CRPS on a fixed validation subset for checkpoint selection.
- Early stopping based on validation performance.
- Multiple independent random seeds to assess run-to-run stability.
- Optional Optuna hyperparameter search on the validation split only.

The exact parameter values for a run should be read from its saved configuration/summary JSON and training logs. The repository includes experiment metadata and logs, but the `.pt` checkpoint weights are intentionally not included in this repository snapshot.

---

## 8. Scenario generation and conformal calibration

`7_calibrate.py` is a post-processing stage. Conformal calibration is **not an additional neural-network layer** and is not learned as part of the diffusion denoiser.

The calibration workflow is:

1. Generate scenario ensembles for the calibration and test samples using the trained model.
2. Use the calibration split to estimate the point-mass adjustment and conformal nonconformity quantiles.
3. Construct prediction intervals from the generated scenario distribution.
4. Apply the calibrated interval adjustment to the test intervals.
5. Report coverage, interval width, and interval score before/after calibration, overall and by relevant groups.

The primary final protocol uses a **90% Mondrian conformal interval** grouped by the previous-day sky-regime proxy. Marginal and trajectory-level calibration results are also recorded in the experiment outputs. The actual target-day regime can be used later to stratify evaluation, but it is not used as an input to make the day-ahead forecast.

Calibration adjusts prediction intervals; it does not need to rewrite the raw scenario trajectories. For this reason, raw-scenario scores and calibrated-interval scores should be interpreted separately.

---

## 9. Evaluation and baseline comparisons

`8_evaluate.py`, `9_baselines.py`, `10_spatial_holdout.py`, and `11_final_test.py` evaluate different aspects of probabilistic forecast quality.

### 9.1 Metrics

| Metric | What it assesses | Preferred interpretation |
|---|---|---|
| CRPS | Marginal probabilistic forecast accuracy | Lower is better. Reported for `k_c` and, where available, physical GHI units. |
| CRPSS | CRPS skill relative to a reference such as climatology (`CLIM`) or persistence (`PERS`) | Positive values indicate improvement over the reference. |
| MAE / RMSE | Error of a point summary in physical irradiance units | Lower is better. |
| Energy score | Multivariate/trajectory-level probabilistic accuracy | Lower is better. |
| Variogram score | Dependence and temporal structure across the forecast trajectory | Lower is better. |
| PIT / rank reliability | Whether the forecast ensemble is statistically calibrated | Examine histogram balance and the reported reliability index. |
| 90% interval coverage | Fraction of observations contained in the nominal 90% prediction interval | Ideally close to the nominal 90%, considered together with interval width. |
| Interval width | Average size of the prediction interval | Narrower is useful only when coverage remains adequate. |
| Interval score | Combines interval width and penalties for observations outside the interval | Lower is better. |

### 9.2 Baseline models

The V2 comparison includes four trained baseline models:

- `base_lstmqr` — LSTM quantile regression.
- `base_transqr` — Transformer quantile regression.
- `base_cvae` — conditional variational autoencoder.
- `base_mcdrop` — Monte Carlo dropout.

The experiment also reports reference forecasts such as same-site climatology (`CLIM`) and previous-day persistence (`PERS`). Comparisons should use the same data split, target, masks, and evaluation definitions.

### 9.3 Spatial generalization

`10_spatial_holdout.py` evaluates whether the model can work in a region excluded from training. The experiment holds out one of the seven regions, trains on the remaining regions, and evaluates the held-out region. The recorded spatial report uses three seeds for the leave-one-region-out runs.

The report distinguishes:

- **In-domain:** the model has been trained with data from the evaluated region.
- **Local:** the region is held out from model training, but its own available satellite climatology is supplied.
- **Zero-shot:** the region is held out and its climatology is replaced by a training-site average.

These settings answer different questions and should not be combined without labeling them.

### 9.4 Statistical testing

The frozen final report records paired comparisons using a moving-block bootstrap over dates (7-day blocks, 2,000 resamples) with a Holm correction for multiple comparisons. The spatial comparison uses an exact sign-flip test with the seven regions as the units. For final claims, use the Holm-adjusted result (`p_holm` / `verdict_holm`) and the relevant spatial test, not only an unadjusted p-value or a single seed.

### 9.5 Snapshot of the primary final temporal test

The following values are transcribed from the saved `Results/final/final_test_report.txt` for `main_small` (five seeds, primary 2020 test protocol):

| Metric | Recorded result |
|---|---:|
| CRPS (`k_c`) | `0.1313 ± 0.0001` |
| CRPS (W/m²) | `77.80` |
| MAE (W/m²) | `110.04` |
| Energy score | `0.5481` |
| Variogram score | `0.05655` |
| CRPSS vs. CLIM | `0.0822 ± 0.0013` |
| Raw 90% coverage (before conformal; after point-mass snap) | `86.7%` |
| Calibrated 90% coverage | `88.1%` |
| Calibrated interval width (W/m²) | `384.1` |
| Realized Overcast coverage | `66.9%` |

These are experiment-specific results, not universal performance guarantees. In particular, the overall calibrated coverage is below the nominal 90%, and the recorded Overcast coverage is substantially lower. The README therefore does not claim that calibration achieves nominal coverage in every sky regime. Consult the full final report and per-regime calibration tables for interpretation.

---

## 10. Repository contents and generated artifacts

The Git repository is the **shared source-and-data record** for the project. It includes the code, raw data used in the reported experiment, processed dataset, metadata, and compact research outputs. Large binary model weights and large generated scenario archives are stored separately in Google Drive and are referenced below.

### 10.1 Files included in this repository

| Path | Contents / status |
|---|---|
| `1_config.py` – `13_fix_dataset_metadata.py` | Main source scripts and supporting utilities. |
| `Dataset/raw/himawari/` | **Included in Git.** Raw NSRDB Himawari PSM v3 site/year CSV files used for the V2 dataset. The recorded QC run contains 135 expected site-year files. |
| `Dataset/metadata/` | Site registry, site metadata, and download log. |
| `Dataset/processed/` | Processed dataset snapshot and metadata, including `aurora_dataset.npz`, `aurora_dataset.json`, and `himawari_qc.parquet`. |
| `Checkpoints/` (JSON/CSV/TXT) | Training summaries, run configurations, and training logs are included to make experiment history inspectable. |
| `Results/` (excluding `Results/scenarios/`) | Selected QC, dataset, tuning, training, calibration, evaluation, baseline, spatial, and final-test reports/tables. |
| `.venv/` | Local Python environment; intentionally excluded. Each collaborator creates their own environment. |
| `Figures/` and figure-generation script | Not included in this repository snapshot. They can be added in a later reviewed update if required. |

### 10.2 Large artifacts stored in Google Drive

The following large artifacts are maintained outside Git to keep cloning, fetching, and reviewing the source repository manageable:

| Artifact | GitHub status | Google Drive contents / purpose |
|---|---|---|
| Trained checkpoint weights (`*.pt`) | Excluded by `.gitignore`; checkpoint JSON/CSV/TXT metadata remain in Git. | Selected trained model weights needed to reproduce the corresponding run and seed. Preserve the original `Checkpoints/<run>/seedN/` directory structure when restoring them. |
| Generated scenarios (`Results/scenarios/`) | Excluded by `.gitignore`. | Generated scenario arrays (for example, `.npz` files) used for forecast inspection and downstream evaluation. Restore them to their matching `Results/scenarios/` paths if a script expects local scenario files. |

**Shared Google Drive folder:** `https://drive.google.com/drive/folders/1X2bpqDJJN_cMqWp8iQhiEPpE09sE5ygs`

Replace the placeholder above with the actual shared-folder URL before publishing this README update. Configure access so the intended GAWIREA collaborators can open the folder. Keep the Drive folder organized by artifact type, run name, seed, and split; do not rename files if the scripts rely on their original paths.

The Drive archive is a companion to this repository, not a substitute for source control. The Git commit records the source code and experiment metadata; the Drive archive stores bulky binary artifacts that are linked to that code/configuration version. When adding or replacing an artifact, record its run name, seed, split, and the matching Git commit (or release) in a small manifest or folder note.

### 10.3 Using the repository and Drive archive together

- **To inspect the research implementation:** clone the Git repository. The raw NSRDB files, processed dataset, source scripts, training logs, metadata, and selected reports are already available in the checkout.
- **To inspect saved forecast scenarios:** obtain the relevant scenario archive from the shared Drive folder and restore it under the matching `Results/scenarios/` path.
- **To regenerate scenarios or rerun evaluation using an existing trained model:** obtain the matching checkpoint weights from Drive and restore the original `Checkpoints/<run>/seedN/` paths before running the relevant scripts.
- **To train a new model from scratch:** the committed raw and processed data are available, but training will create new checkpoint files locally. Do not overwrite the archived final checkpoints unless a new experiment is intentionally being started and documented.

The raw data and processed dataset in Git correspond to the recorded V2 research snapshot. If the data are refreshed or the preprocessing procedure changes, treat the output as a new dataset/experiment version and document the change rather than silently replacing the research inputs.

---

## 11. Installation and environment setup

The local `.venv` is not part of the repository. Each collaborator should create their own environment and install dependencies compatible with their operating system and CPU/GPU setup. The raw NSRDB CSV files used by the committed experiment are already present after cloning, so a collaborator does not need to download them again just to run the QC and dataset-building stages.

Example for Windows PowerShell:

```powershell
# From the repository root
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

The main pipeline uses Python packages including PyTorch, NumPy, pandas, and PyArrow. The training/tuning and download/analysis stages may require additional packages used by their scripts, including Optuna and Requests. Install a PyTorch build compatible with the machine's CUDA setup if GPU training is required: https://pytorch.org/get-started/locally/.

> **Dependency note:** This repository snapshot does not include a fully pinned dependency lock file. For reproducibility, record the Python version, package versions, CUDA/PyTorch build, GPU, and command-line arguments used for each new run. The existing run metadata records environment information for the experiments already completed.

### NSRDB access credentials

The downloader requires the NSRDB access details configured by the project. Provide your own credentials through the local environment/configuration; do not commit API keys, passwords, or personal credentials to GitHub.

Example PowerShell session variables (use your own values):

```powershell
$env:NREL_API_KEY = "YOUR_API_KEY"
$env:NREL_EMAIL = "your_email@example.com"
```

Check `1_config.py` and `2_download_himawari.py` for the exact access configuration expected by the version you are running. Never paste real credentials into a README, source file, issue, or commit.

---

## 12. Running the pipeline

Run commands from the repository root, where `1_config.py` is located. The following illustrates the intended order for a full reproduction. Review the settings and outputs before running expensive or destructive stages.

```powershell
# 1. Inspect the central configuration
python 1_config.py

# 2. Verify the raw source files already included in the repository
$rawCount = (Get-ChildItem .\Dataset\raw\himawari -Recurse -File -Filter *.csv).Count
Write-Host "Raw Himawari CSV files found: $rawCount (expected: 135)"

# 2 (optional). Run the downloader only if files are missing/incomplete
# or if you intentionally need to refresh the source archive.
# python 2_download_himawari.py

# 3. Run quality control on the committed raw files
python 3_quality_control.py

# 4. Build the processed site-day dataset only for a deliberate new run
# python 4_build_dataset.py

# 5. Check the model definition / self-test
python 5_model.py

# 6. Optional: search hyperparameters using validation data only
python 6_train.py --tune 30

# 6. Train the primary small model with the selected parameters and five seeds
python 6_train.py --params Results/tuning/main_best_params.json --seeds 0,1,2,3,4 --name small --base-ch 24

# 7–8. Generate scenarios, calibrate intervals, and evaluate
python 7_calibrate.py --run main_small
python 8_evaluate.py --run main_small

# 9–11. Baseline, spatial, and final-protocol analyses
python 9_baselines.py
python 10_spatial_holdout.py --ga-base-ch 24
python 11_final_test.py
```

The optional alternative temporal experiment is invoked using the options documented by the scripts (for example, the `--alt` option in the final-test script). Do not combine its results with the primary 2020 test without clearly identifying the protocol.

### Important safeguards before rerunning

- **Do not use the final test split for tuning or calibration.** The primary 2020 test is reserved for final reporting and is marked as opened once in the frozen protocol.
- **Do not rebuild the processed dataset casually.** `4_build_dataset.py` regenerates `aurora_dataset.npz`; changing configuration, source files, or QC rules can change the samples and invalidate comparability with the saved checkpoints/results. Rebuild only when intentionally starting a new, fully documented experiment.
- **Do not treat `5_model.py` as a training command.** It defines the architecture and can perform checks; `6_train.py` performs training.
- **Before regenerating scenarios or evaluating with an existing trained model, restore the matching `.pt` checkpoint weights from the shared Google Drive folder.** The weights are not included in Git; preserve the `Checkpoints/<run>/seedN/` paths.
- **Before using previously generated scenario archives, restore the matching files from Google Drive under `Results/scenarios/`.** Keep run, seed, and split names unchanged.
- **Keep run names, seeds, parameters, and split definitions consistent** across training, calibration, evaluation, and final analysis. Do not mix checkpoints or scenario files from different runs/commits.
- **Do not rename the numbered scripts without auditing imports and references.** Some scripts import other modules using their filenames.

For collaborators who only need to inspect the committed research record, start with `README.md`, `1_config.py`, `4_build_dataset.py`, `5_model.py`, `Results/dataset/dataset_report.txt`, `Results/final/frozen_protocol.json`, and `Results/final/final_test_report.txt`.

---

## 13. Reproducibility checklist

Before reporting a new result, verify that:

- [ ] The data source/product, site registry, and years are recorded.
- [ ] Forecast inputs contain only information available by the end of day `D-1`, plus deterministic target-day solar geometry.
- [ ] The target is clearly identified as `k_c` or converted GHI, with units stated.
- [ ] Train, validation, calibration, and test partitions follow the selected protocol.
- [ ] `m_y` is applied consistently in training and evaluation.
- [ ] Calibration quantiles are fitted only on the calibration split.
- [ ] The final test split is not used for model selection or tuning.
- [ ] Multiple seeds and the relevant baseline models are reported.
- [ ] CRPS, trajectory-level scores, coverage, interval width, and regime-specific results are considered together.
- [ ] Spatial results identify whether they are in-domain, local, or zero-shot.
- [ ] Code commit, configuration, checkpoint hashes, software versions, and run commands are retained.
- [ ] The Drive checkpoint/scenario files match the documented run, seed, split, and Git commit; collaborators have permission to access them.

---

## 14. Citation, data acknowledgement, and permissions

If you use GenerativeAURORA in academic work, cite the associated paper/preprint once its bibliographic details are finalized. Until then, retain the repository URL, commit hash, configuration, and experiment protocol used to generate each result.

The project uses solar and meteorological observations from the National Solar Radiation Database (NSRDB), including the Himawari 2016–2020 PSM v3 product. NSRDB describes its data downloads as publicly available at no cost; nevertheless, collaborators should follow the current NSRDB data-use and citation guidance when redistributing or publishing results based on these data: [NSRDB data downloads and product information](https://developer.nlr.gov/docs/solar/nsrdb/) and [NSRDB](https://nsrdb.nlr.gov/). The inclusion of raw data in this private research repository does not remove the need to acknowledge the original data source.

**License and reuse:** No open-source license is included in this repository snapshot. Unless and until the project maintainers add an applicable license and confirm the relevant ownership/permission arrangements, this repository should be treated as research code with reuse, modification, and redistribution subject to maintainer approval. Contact the GAWIREA repository maintainers for permission questions.

---

## 15. Suggested reading order

For a new collaborator, the following order gives a practical overview without requiring them to read every script first:

1. `1_config.py` — understand the sites, years, splits, and experiment settings.
2. `4_build_dataset.py` and `Results/dataset/dataset_report.txt` — understand how each site-day sample and its masks are built.
3. `5_model.py` — understand the encoders, conditioning, and diffusion U-Net.
4. `6_train.py` and `Results/final/frozen_protocol.json` — understand training, checkpoint selection, and the chosen primary run.
5. `7_calibrate.py` — understand scenario generation and conformal interval calibration.
6. `8_evaluate.py` and `9_baselines.py` — understand probabilistic metrics and baseline comparisons.
7. `10_spatial_holdout.py` and `11_final_test.py` — understand spatial generalization and the final statistical evaluation.
8. Section 10 and the shared Google Drive archive — locate the matching trained checkpoint weights and generated scenario files when you need to reproduce or inspect saved forecasts.

The intended execution order is defined in [Section 3](#3-main-scripts); this reading order is only a guide for understanding the codebase.
