# ☀️ Solar PV Fault Detection & Classification

> **Author:** Navya Khandelwal · **Domain:** Supervised Multi-Class Classification (Leakage-Aware Solar-Day Evaluation & Engineered ANN)

[![Live Demo](https://img.shields.io/badge/🚀%20Live%20Demo-Streamlit%20Cloud-brightgreen?style=for-the-badge)](https://pv-fault-detection-dpj49atcaxkqhgmahgjxjo.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![Tests](https://img.shields.io/badge/Tests-pytest%20%2B%20AppTest-success?style=for-the-badge)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)

> 🌐 **Live Interactive Dashboard:** https://pv-fault-detection-dpj49atcaxkqhgmahgjxjo.streamlit.app

---

## Executive Summary

Photovoltaic (PV) arrays experience electrical and environmental faults—short circuits, open circuits, resistive degradation, and partial shading—whose signatures vary nonlinearly with irradiance and module temperature.

This project implements a supervised **5-class fault classification** pipeline over **6 raw sensor measurements** (`irr`, `pvt`, `idc1`, `idc2`, `vdc1`, `vdc2`) across **5 operating conditions** (`f_nv ∈ {0..4}`), audited and upgraded across three model generations (**V1 → V2 → V3**):

- **Leakage-Aware Solar-Day Splitting (`pv_evaluation.py`):** Segments the `1,373,798`-row 1 Hz sensor stream at nighttime irradiance midpoints into **16 whole solar days**, splitting train (`10` days), validation (`3` days), and test (`3` days) **before** any resampling or scaling (`0` overlapping rows, minimum `41,906`-row nighttime buffer across split transitions).
- **V1 Legacy Baseline (`solar_pv_ann.keras`, `837` params):** Original `6 → 32 → 16 → 5` ANN trained on a random `25,000`-row balanced split (`98.44%` balanced holdout accuracy in `results.txt`), which drops to **`94.38%`** (`0.9414` macro F1, `13,408` Normal → Shadowing false alarms) on the natural-prevalence day-block test set (`evaluation.json`).
- **V2 Fresh Leakage-Free Retrain (`solar_pv_ann_v2.keras`, `2,693` params):** Fresh `6 → 64 → 32 → 5` ANN trained strictly on the day-block training split with train-only scaling (`StandardScaler` fit on `857,533` raw training rows), prior-aware majority capping (`Normal: 60,000`, `Shadowing: 15,000`), and square-root damped class weights. Single-pass test evaluation (`evaluation_v2.json`) improves accuracy to **`98.50%`** (`0.9572` macro F1, **`2,766`** Normal → Shadowing false alarms — `-79.4%` vs. V1).
- **V3 Engineered-Feature ANN (`solar_pv_ann_v3_engineered.keras`, `997` params — Active Serving Model):** Adds 5 row-wise inter-string electrical features (`v_diff`, `i_diff`, `p1`, `p2`, `p_diff` → `11` inputs, `11 → 32 → 16 → 5`). On the natural-distribution **validation split** (`259,034` rows, `evaluation_v3_engineered.json`), V3 reaches **`99.78%`** validation accuracy (`0.9921` macro F1, `0.9953` macro PR-AUC, `183` Normal → Shadowing false alarms). **V3 test evaluation (`test_days = [7, 10, 15]`) is intentionally deferred (`test_set_evaluated: false`).**
- **Shared Inference & Streamlit Dashboard (`pv_fault.py`, `app.py`, `predict.py`):** Accepts the 6 raw sensor readings, validates physical bounds, computes the 5 inter-string features in exact training order, and serves V3 in the 4-tab Streamlit UI while preserving V1/V2 compatibility.

---

## Project Architecture

```text
Offline Splitting, Feature Engineering & Training (pv_evaluation.py + main.py)
  dataset_elec.mat + dataset_amb.mat (1,373,798 rows, 16 solar days)
         │
         ▼  Nighttime-midpoint solar-day split BEFORE resampling:
         │    Train: Days [0,1,2,3,4,5,8,11,12,13]  (857,533 rows)
         │    Val:   Days [6, 9, 14]                (259,034 rows, natural prevalence)
         │    Test:  Days [7, 10, 15]               (257,231 rows, natural prevalence)
         ▼  Train-only StandardScaler + train-only capping (87,657 rows) + sqrt class weights
         ├──▶ solar_pv_ann_v2.keras / solar_pv_scaler_v2.pkl / evaluation_v2.json
         └──▶ solar_pv_ann_v3_engineered.keras / solar_pv_scaler_v3_engineered.pkl / evaluation_v3_engineered.json
              (11 features: 6 base + v_diff, i_diff, p1, p2, p_diff; validation-only so far)

Shared Serving & Verification Layer
  pv_fault.py (imports add_engineered_features & ENGINEERED_FEATURES from pv_evaluation.py)
    ├── Validation (finite checks, FEATURE_BOUNDS, typical-range warnings)
    ├── Auto-aligned inference (6 features for V1/V2; 11 features for V3)
    ├── Single & batch CSV classification (predict_fault, predict_batch)
    └── Structured JSON & legacy results.txt loaders
         │
         ├──▶ app.py     (4-tab Streamlit dashboard serving V3 + validation ablation)
         ├──▶ predict.py (CLI supporting --version v3|v2|v1, default v3)
         └──▶ tests/     (29 pytest unit, contract, leakage, and AppTest UI tests)
```

---

## Dataset & Leakage-Free Methodology

The raw dataset (`dataset_elec.mat` + `dataset_amb.mat`, excluded from git due to file size) contains **1,373,798 rows** (~16 days at ~1 Hz) across **6 numeric predictors** and **1 integer label** (`f_nv`). Because adjacent 1 Hz observations exhibit lag-1 autocorrelation `> 0.9997`, random row splitting leaks near-identical time steps across train and test.

### Input Features (`ENGINEERED_FEATURES` Order)

| Order | Column | Formula / Measurement | Typical Range | Physical Bounds |
|---|---|---|---|---|
| 1 | `irr` | Solar Irradiance (W/m²) | `0.0 – 1500.0` | `-5.0 – 2000.0` |
| 2 | `pvt` | PV Module Temperature (°C) | `-10.0 – 90.0` | `-40.0 – 120.0` |
| 3 | `idc1` | String 1 DC Current (A) | `0.0 – 15.0` | `-1.0 – 50.0` |
| 4 | `idc2` | String 2 DC Current (A) | `0.0 – 15.0` | `-1.0 – 50.0` |
| 5 | `vdc1` | String 1 DC Voltage (V) | `0.0 – 450.0` | `-5.0 – 1000.0` |
| 6 | `vdc2` | String 2 DC Voltage (V) | `0.0 – 450.0` | `-5.0 – 1000.0` |
| 7 | `v_diff` | `vdc1 - vdc2` (String voltage delta, V) | Derived row-wise | — |
| 8 | `i_diff` | `idc1 - idc2` (String current delta, A) | Derived row-wise | — |
| 9 | `p1` | `idc1 * vdc1` (String 1 power, W) | Derived row-wise | — |
| 10 | `p2` | `idc2 * vdc2` (String 2 power, W) | Derived row-wise | — |
| 11 | `p_diff` | `p1 - p2` (String power delta, W) | Derived row-wise | — |

### Natural Class Distribution Across Solar-Day Splits

| Label (`f_nv`) | Condition | Raw Full (`1,373,798`) | Train Days (`857,533`) | Val Days (`259,034`) | Test Days (`257,231`) |
|---|---|---:|---:|---:|---:|
| `0` | **Normal** | `1,162,931` (`84.65%`) | `721,980` (`84.19%`) | `217,378` (`83.92%`) | `223,573` (`86.92%`) |
| `1` | **Short-Circuit** | `5,999` (`0.44%`) | `3,638` (`0.42%`) | `1,179` (`0.46%`) | `1,182` (`0.46%`) |
| `2` | **Degradation** | `10,371` (`0.75%`) | `5,406` (`0.63%`) | `3,788` (`1.46%`) | `1,177` (`0.46%`) |
| `3` | **Open-Circuit** | `6,024` (`0.44%`) | `3,613` (`0.42%`) | `1,206` (`0.47%`) | `1,205` (`0.47%`) |
| `4` | **Shadowing** | `188,473` (`13.72%`) | `122,896` (`14.33%`) | `35,483` (`13.70%`) | `30,094` (`11.70%`) |

- **Train-only preprocessing (V2 & V3):** `StandardScaler` is fit exclusively on the `857,533` raw training rows. Majority classes in training only are capped without replacement (`Normal: 60,000`, `Shadowing: 15,000`, all minority faults kept → `87,657` rows, `0` duplicates) with square-root damped class weights (`class_weight_power = 0.5`). Validation and test sets remain untouched at natural prevalence.

---

## Model Evolution & Honest Evaluation Results

### 1. Day-Block Test Set Comparison: V1 vs. V2 (`Days [7, 10, 15]`, `257,231` rows)

| Model | Features | Params | Test Accuracy | Macro F1 | Macro PR-AUC | Normal → Shadowing FA | Source |
|---|---|---:|---:|---:|---:|---:|---|
| **V1 Legacy ANN** | `6` | `837` | `94.38%` | `0.9414` | `0.9898` | `13,408` | [evaluation.json](evaluation.json) |
| **V1 excl. legacy `X_train` (`253,804` rows)** | `6` | `837` | `94.33%` | `0.9274` | `0.9887` | `13,364` | [evaluation.json](evaluation.json) |
| **V2 Fresh ANN** | `6` | `2,693` | **`98.50%`** | **`0.9572`** | `0.9875` | **`2,766`** | [evaluation_v2.json](evaluation_v2.json) |

- **V2 Test Per-Class (`257,231` rows):** `Normal` F1 `0.9922` (`P=0.9968`, `R=0.9876`), `Short-Circuit` F1 `0.9834` (`P=0.9673`, `R=1.0000`), `Degradation` F1 `0.8865` (`P=0.7967`, `R=0.9992`), `Open-Circuit` F1 `0.9861` (`P=0.9726`, `R=1.0000`), `Shadowing` F1 `0.9377` (`P=0.9129`, `R=0.9638`).
- **Remaining V2 Test Bottleneck:** `297` `Shadowing` rows in `test_days` were classified as `Degradation`, lowering `Degradation` test precision to `79.67%`.

### 2. V3 Feature-Engineering Ablation — Validation Split Only (`Days [6, 9, 14]`, `259,034` rows)

> **Important:** Per Phase 3 protocol (`"test_set_evaluated": false` in [evaluation_v3_engineered.json](evaluation_v3_engineered.json)), `test_df` was kept completely untouched during feature-engineering experimentation. Validation gains below do **not** yet establish test-set generalization.

| Experiment Arm | Features | Arch (Params) | Val Accuracy | Val Macro F1 | Val Macro PR-AUC | Normal → Shadowing FA | Shadowing → Degradation |
|---|---|---:|---:|---:|---:|---:|---:|
| `ablation_6_features` (controlled) | `6` | `64×32` (`2,693`) | `98.01%` | `0.9772` | `0.9872` | `2,895` | `63` |
| `ablation_8_diff_features` (controlled) | `8` (`+ v_diff, i_diff`) | `64×32` (`2,821`) | `99.56%` | `0.9895` | `0.9960` | `527` | `52` |
| `ablation_11_engineered_64_32` (controlled) | `11` (full) | `64×32` (`3,013`) | `99.75%` | `0.9913` | `0.9964` | **`156`** | **`52`** |
| **`candidate_11_engineered_32_16` (V3 selected)** | **`11` (full)** | **`32×16` (`997`)** | **`99.78%`** | **`0.9921`** | **`0.9953`** | `183` | `56` |

#### V3 Selected Model Per-Class Validation Breakdown (`259,034` rows)

| Class | Precision | Recall | F1 | PR-AUC | Support |
|---|---:|---:|---:|---:|---:|
| **Normal** | `0.9987` | `0.9992` | `0.9990` | `1.0000` | `217,378` |
| **Short-Circuit** | `0.9601` | `1.0000` | `0.9796` | `0.9945` | `1,179` |
| **Degradation** | `0.9851` | `0.9966` | `0.9908` | `0.9827` | `3,788` |
| **Open-Circuit** | `0.9975` | `1.0000` | `0.9988` | `1.0000` | `1,206` |
| **Shadowing** | `0.9948` | `0.9897` | `0.9922` | `0.9991` | `35,483` |

### 3. V3 4-Fold Leave-One-Fault-Day-Out Cross-Validation (`13` Non-Test Days Only)

To evaluate V3 generalization across distinct solar days without touching the held-out test set (`Days [7, 10, 15]`, `"test_set_evaluated": false` in [evaluation_v3_cv4fold.json](evaluation_v3_cv4fold.json)), each fold holds out one balanced group of days (`1,116,567` 24h rows; `493,827` daytime rows with `irr >= 20.0` W/m²). Within each fold, an `inner_es_day` is carved strictly from `train_days` so `StandardScaler`, training balancing (`Normal <= 60,000`, `Shadowing <= 15,000`, `class_weight_power = 0.5`), early stopping, and `[32, 16]` vs. `[64, 32]` architecture selection never see the outer validation fold (`outer_val_fold_touched_during_training: false`).

| Fold | Val Days | Inner ES Day | Selected Arch (`Params`) | 24h Acc / Macro F1 / PR-AUC | Daytime Acc / Macro F1 / PR-AUC | Daytime `N → Shad` / `Shad → N` |
|---|---|---:|---|---:|---:|---:|
| `fold_1` | `[0, 8, 11]` | `14` | `64×32` (`3,013`) | `99.47%` / `0.9833` / `0.9990` | `98.81%` / `0.9823` / `0.9990` | `898` / `171` |
| `fold_2` | `[1, 4, 6, 12]` | `14` | `64×32` (`3,013`) | `99.78%` / `0.9918` / `0.9950` | `99.51%` / `0.9913` / `0.9950` | `503` / `191` |
| `fold_3` | `[2, 5, 13]` | `14` | `32×16` (`997`) | `99.65%` / `0.9836` / `0.9940` | `99.19%` / `0.9829` / `0.9940` | `677` / `92` |
| `fold_4` | `[3, 9, 14]` | `13` | `64×32` (`3,013`) | `99.67%` / `0.9911` / `0.9918` | `99.29%` / `0.9905` / `0.9920` | `590` / `125` |
| **Pooled OOF** | All `13` non-test | — | — | **`99.65%`** / **`0.9879`** / — | **`99.22%`** / **`0.9872`** / — | **`2,668`** / **`579`** |
| **Fold Mean ± Std** | Across `4` folds | — | — | `99.64% ± 0.11%` / `0.9874 ± 0.0040` / `0.9949 ± 0.0026` | `99.20% ± 0.25%` / `0.9868 ± 0.0042` / `0.9950 ± 0.0025` | `667.0` mean `N → Shad` |

- **Pooled Daytime Per-Class (`493,827` rows, `3,846` errors):** `Normal` F1 `0.9948` (`P=0.9982`, `R=0.9915`, `316,618`), `Short-Circuit` F1 `0.9834` (`P=0.9711`, `R=0.9961`, `4,817`), `Degradation` F1 `0.9724` (`P=0.9855`, `R=0.9598`, `9,194`), `Open-Circuit` F1 `0.9973` (`P=0.9946`, `R=1.0000`, `4,819`), `Shadowing` F1 `0.9882` (`P=0.9815`, `R=0.9951`, `158,379`).
- **CV Regime & Polarity Limitations:** Across the `13` non-test days, `String-1 Short-Circuit` (`0 / 4,817` rows) and steady-state `String-1 Degradation` (`0` steady episodes) are absent; all `Short-Circuit`, `Degradation`, and `Open-Circuit` samples occur strictly above `800` W/m² (`0` below `800` W/m²); and `Open-Circuit` polarity is asymmetric between Fold 2 (`Day 12`, String-2 only: `0 / 1,206`) and Fold 4 (`Day 14`, `99%` String-1: `1,194 / 12`).

### 4. Legacy V1 Reference (`results.txt` — Historical Balanced `5,000`-Row Random Split)

For historical traceability, [results.txt](results.txt) preserves the original V1 balanced-split benchmark (`5,000` test rows, `1,000`/class): **ANN V1 (`837` params)** achieved `98.44%` balanced accuracy (`4,922 / 5,000` correct, `67 of 78` errors Normal ↔ Shadowing), alongside `XGBoost` (`99.52%`), `Random Forest` (`99.36%`), `Decision Tree` (`99.00%`), `SVM` (`97.92%`), and `Logistic Regression` (`94.22%`). Because that split mixed consecutive 1 Hz samples across train and test, V2/V3 day-block evaluations supersede those figures.

---

## Installation & Usage

### Prerequisites
- **Python 3.12** recommended (matches CI and `pyproject.toml`).

### 1. Run the Streamlit Dashboard (Inference Only)
```bash
git clone https://github.com/ninjanavya/solar-pv-fault-detection.git
cd solar-pv-fault-detection

python -m venv .venv
.venv\Scripts\activate          # Windows (Linux/macOS: source .venv/bin/activate)

pip install -r requirements.txt
streamlit run app.py
```

### 2. Run CLI Inference & Automated Tests
```bash
pip install -r requirements-train.txt
python predict.py                  # V3 (default, 11 engineered features)
python predict.py --version v2     # V2 (6 features, day-block trained)
python predict.py --version v1     # V1 (legacy 6-feature baseline)
pytest -v
```
The test suite (**`34` tests** across [tests/test_pv_fault.py](tests/test_pv_fault.py), [tests/test_evaluation.py](tests/test_evaluation.py), and [tests/test_app.py](tests/test_app.py)) verifies input validation, V1/V3 model & scaler contracts (`15/15` on `samples.csv`), leakage-free solar-day splitting, 4-fold CV isolation and aggregation, derived feature arithmetic and leakage isolation, evaluation JSON invariants, and Streamlit UI flows via `AppTest`.

### 3. Reproduce Evaluation & Training (Requires `.mat` Files)
Place `dataset_elec.mat` and `dataset_amb.mat` in the repository root:
```bash
python main.py --mode evaluate-existing   # Reproduces evaluation.json (V1 on day-block split)
python main.py --mode train               # Reproduces V2 artifacts + evaluation_v2.json
python main.py --mode train-engineered    # Reproduces V3 artifacts + evaluation_v3_engineered.json (val only)
python main.py --mode cv-4fold-v3         # Reproduces evaluation_v3_cv4fold.json (13 non-test days CV)
```

---

## Repository Layout

```text
├── app.py                              # 4-tab Streamlit dashboard (serves V3 + validation ablation)
├── pv_fault.py                         # Shared validation, V1/V2/V3 inference, and JSON/results loaders
├── pv_evaluation.py                    # Nighttime-midpoint day splitting, 4-fold CV helpers, derived features, PR-AUC metrics
├── predict.py                          # CLI single-sample inference (--version v3|v2|v1)
├── main.py                             # CLI for Phase 1-3 evaluation/training and 4-fold V3 CV
├── tests/
│   ├── test_pv_fault.py                # Input validation, V1/V3 model contracts, and metrics-sync tests
│   ├── test_evaluation.py              # Day-block split, train-only balancing, derived feature & JSON tests
│   └── test_app.py                     # Streamlit AppTest UI smoke, history, and batch CSV tests
├── docs/                               # Legacy V1 plots and screenshot
├── .github/workflows/ci.yml            # GitHub Actions CI (ruff + pytest on Python 3.12)
├── pyproject.toml                      # pytest and ruff configuration
├── requirements.txt                    # Runtime / Streamlit Cloud dependencies
├── requirements-train.txt              # Training, experiment, linting, and testing dependencies
├── run_app.bat                         # Windows launcher (.venv preferred, py -3.12 fallback)
├── samples.csv                         # 15 demo rows (3 per class)
├── solar_pv_ann.keras                  # V1 legacy ANN (6→32→16→5, 837 params)
├── solar_pv_scaler.pkl                 # V1 legacy StandardScaler
├── solar_pv_ann_v2.keras               # V2 day-block ANN (6→64→32→5, 2,693 params)
├── solar_pv_scaler_v2.pkl              # V2 train-only StandardScaler
├── solar_pv_ann_v3_engineered.keras    # V3 engineered ANN (11→32→16→5, 997 params)
├── solar_pv_scaler_v3_engineered.pkl   # V3 11-feature train-only StandardScaler
├── evaluation.json                     # Phase 1: V1 evaluated on day-block val/test splits
├── evaluation_v2.json                  # Phase 2: V2 validation selection + single-pass test metrics
├── evaluation_v3_engineered.json       # Phase 3: V3 validation-only ablation (test_set_evaluated=false)
├── evaluation_v3_cv4fold.json          # Phase 3: V3 4-fold leave-one-fault-day-out CV on 13 non-test days
├── results.txt                         # Legacy V1 balanced-split training & benchmark log
└── LICENSE                             # MIT License
```

---

## Limitations & Future Scope

### Current Limitations
- **V3 test evaluation pending:** V3 metrics in `evaluation_v3_engineered.json` are from the validation split (`Days [6, 9, 14]`) only (`test_set_evaluated: false`). Single-pass evaluation on `Days [7, 10, 15]` is required before claiming test-set improvement over V2.
- **Residual Shadowing → Degradation confusion:** On validation, `52–56` `Shadowing` rows are still misclassified as `Degradation`, particularly near fault-switching transitions and high-irradiance partial shading.
- **4-fold CV class-polarity and irradiance-regime gaps:** Even across all `13` non-test days, `String-1 Short-Circuit` (`0` rows), steady-state `String-1 Degradation`, and faults below `800` W/m² (`Short-Circuit`/`Degradation`/`Open-Circuit`) are absent from the recorded dataset, while `Open-Circuit` folds test asymmetric string polarities (`Day 12` String-2 vs. `Day 14` String-1).
- **Single-plant 16-day campaign:** All `train`, `val`, and `test` days originate from one 16-day campaign on one 5 kW plant with repeated fault-injection protocols on Days `11–15`, so metrics do not measure cross-site or seasonal generalization.
- **Demo sample provenance:** `samples.csv` still draws `7` rows from `train_days`, `4` from `val_days`, and `4` from `test_days`.
- **Uncalibrated softmax scores:** Displayed confidence scores are raw softmax outputs rather than calibrated probabilities.

### Future Scope
- Run a final single-pass V3 evaluation on the held-out day-block test set (`Days [7, 10, 15]`) and update Tab 3 + `README.md` with the resulting test metrics.
- Benchmark tree ensembles (XGBoost / LightGBM) with the 11 engineered features under the same day-block split and calibrate output probabilities (temperature scaling / isotonic regression).
- Regenerate `samples.csv` strictly from held-out `test_days` and refresh `docs/` screenshots for the V3 dashboard.
