# ☀️ Solar PV Fault Detection & Classification

> **Author:** Navya Khandelwal · **Domain:** Supervised Multi-Class Classification (ANN & Classical ML Benchmarks)

[![Live Demo](https://img.shields.io/badge/🚀%20Live%20Demo-Streamlit%20Cloud-brightgreen?style=for-the-badge)](https://pv-fault-detection-dpj49atcaxkqhgmahgjxjo.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![Tests](https://img.shields.io/badge/Tests-pytest%20%2B%20AppTest-success?style=for-the-badge)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)

> 🌐 **Live Interactive Dashboard:** https://pv-fault-detection-dpj49atcaxkqhgmahgjxjo.streamlit.app

---

## Executive Summary

Photovoltaic (PV) arrays suffer electrical and environmental faults—short circuits, open circuits, gradual degradation, and partial shading—that reduce energy yield and create safety risks. Because fault signatures shift nonlinearly with solar irradiance and cell temperature, static threshold rules trigger false alarms or miss developing faults.

This project implements an end-to-end **supervised multi-class classification** pipeline over **6 sensor measurements** (`irr`, `pvt`, `idc1`, `idc2`, `vdc1`, `vdc2`) across **5 operating conditions** (`f_nv ∈ {0..4}`):

- **Reproducible ML Pipeline (`main.py`):** Loads `1,373,798` raw sensor rows, balances classes without duplication (`25,000` rows), applies leakage-free scaling (`StandardScaler` fit on training split only), trains a compact **837-parameter ANN** (`98.44%` balanced test accuracy), and benchmarks it against 5 classical ML models.
- **Shared Validation & Inference Module (`pv_fault.py`):** Centralizes schema enforcement, physical bounds checking, single-row and batch inference, and automatic parsing of `results.txt` so UI metrics stay synchronized with training outputs.
- **Production-Style Streamlit Dashboard (`app.py`):** Supports real-time single-sample diagnosis, session prediction history with CSV export, validated batch CSV classification, and interactive evaluation charts.
- **Automated Verification (`tests/` + GitHub Actions CI):** 16 unit, contract, and Streamlit `AppTest` UI tests verified via `pytest`.

---

## Dashboard Preview

![Solar PV Fault Detection Dashboard](docs/app_screenshot.png)

*4-tab Streamlit dashboard (`Predict`, `Batch CSV`, `Model Performance`, `How It Works`) showing single-sample classification, class probability breakdown, and session prediction history.*

---

## Project Architecture

```text
Offline Training & Benchmarking (main.py)
  dataset_elec.mat + dataset_amb.mat (1,373,798 rows)
         │
         ▼  Balance (5,000/class) → Stratified 80/20 Split → StandardScaler (train fit only)
         ▼  Train ANN (6→32→16→5) + Benchmark LR / DT / RF / SVM / XGBoost
         ├──▶ solar_pv_ann.keras     (trained 837-param Keras model)
         ├──▶ solar_pv_scaler.pkl    (fitted StandardScaler)
         ├──▶ samples.csv            (15 demo rows, 3 per class)
         └──▶ results.txt            (single source of truth for evaluation metrics)

Shared Core & Serving Layer
  pv_fault.py
    ├── Constants & physical bounds (FEATURES, CLASS_NAMES, FEATURE_BOUNDS)
    ├── load_assets()               (path-safe loading from repo root)
    ├── validate_sensor_inputs()    (finite checks, physical limits, typical-range warnings)
    ├── predict_fault()             (single-observation DataFrame scaling + forward pass)
    ├── predict_batch()             (vectorized CSV validation, batch inference, ground-truth match)
    └── load_evaluation_summary()   (parses results.txt dynamically)
         │
         ├──▶ app.py                 (4-tab Streamlit dashboard + session history + Altair charts)
         ├──▶ predict.py             (CLI single-sample inference)
         └──▶ tests/                 (pytest unit, model-contract, sync, and AppTest UI suite)
```

---

## Dataset Details

The training dataset merges two MATLAB sensor files (`dataset_elec.mat` and `dataset_amb.mat`, excluded from git due to file size) containing **1,373,798 rows** and **7 variables** (6 numeric predictors + 1 integer class target `f_nv`).

### Input Features (Fixed Inference Order)

| Order | Column | Measurement | Typical Operating Range | Physical Validation Bounds |
|---|---|---|---|---|
| 1 | `irr` | Solar Irradiance (W/m²) | `0.0 – 1500.0` | `-5.0 – 2000.0` |
| 2 | `pvt` | PV Module Temperature (°C) | `-10.0 – 90.0` | `-40.0 – 120.0` |
| 3 | `idc1` | String 1 DC Current (A) | `0.0 – 15.0` | `-1.0 – 50.0` |
| 4 | `idc2` | String 2 DC Current (A) | `0.0 – 15.0` | `-1.0 – 50.0` |
| 5 | `vdc1` | String 1 DC Voltage (V) | `0.0 – 450.0` | `-5.0 – 1000.0` |
| 6 | `vdc2` | String 2 DC Voltage (V) | `0.0 – 450.0` | `-5.0 – 1000.0` |

> *Note:* Raw dataset observations include minor sensor zero-offset noise (e.g., `irr` down to `-0.0381`), which `FEATURE_BOUNDS` accommodates while rejecting impossible negatives, `NaN`, or `Inf`.

### Target Classes & Raw Class Imbalance

| Label (`f_nv`) | Condition | Raw Count | Raw Share | Balanced Sample |
|---|---|---|---|---|
| `0` | **Normal** | `1,162,931` | `84.65%` | `5,000` |
| `1` | **Short-Circuit** | `5,999` | `0.44%` | `5,000` |
| `2` | **Degradation** | `10,371` | `0.75%` | `5,000` |
| `3` | **Open-Circuit** | `6,024` | `0.44%` | `5,000` |
| `4` | **Shadowing** | `188,473` | `13.72%` | `5,000` |
| **Total** | — | **`1,373,798`** | **`100.0%`** | **`25,000`** |

- **Balancing (`SEED=42`):** Sampled **without replacement** (`replace = len(cls_df) < 5000`) to `5,000` rows per class → `0` duplicate rows in `balanced_df`.
- **Splitting & Scaling:** Stratified `80/20` split (`20,000` train / `5,000` test, verified `0` overlapping rows between train and test). `StandardScaler` is fit on `X_train` only. During ANN fitting, `validation_split=0.2` uses `16,000` training rows and `4,000` validation rows.

![Original Class Distribution](docs/class_distribution.png)

---

## ANN Architecture & Width Ablation

The neural network is a compact 3-layer `tf.keras.Sequential` MLP designed for low-latency tabular inference:

| Layer | Output Shape | Activation | Parameters |
|---|---|---|---|
| Input | `(None, 6)` | — | `0` |
| Dense 1 | `(None, 32)` | ReLU | `224` (`6×32 + 32`) |
| Dense 2 | `(None, 16)` | ReLU | `528` (`32×16 + 16`) |
| Dense Output | `(None, 5)` | Softmax | `85` (`16×5 + 5`) |
| **Total** | **`(None, 5)`** | — | **`837`** |

- **Training Configuration:** `Adam` optimizer · `sparse_categorical_crossentropy` loss · `batch_size=64` · `20` epochs · `SEED=42`.

### Hidden-Layer Width Ablation (Verified in `results.txt`)

| Hidden Layers | Trainable Parameters | Validation Accuracy | Test Accuracy |
|---|---|---|---|
| `(8, 4)` | `117` | `96.45%` | `96.00%` |
| `(16, 8)` | `293` | `98.15%` | `97.84%` |
| **`(32, 16)` (selected)** | **`837`** | **`98.60%`** | **`98.44%`** |
| `(64, 32)` | `2,693` | `98.85%` | `98.40%` |

Increasing capacity to `(64, 32)` (>3× parameters) slightly reduced test accuracy (`98.40%`), confirming `(32, 16)` as the best bias–variance tradeoff among tested MLP sizes.

---

## Verified Evaluation Results (`results.txt`)

### ANN Holdout Metrics (`5,000` Balanced Test Samples)

- **Test Accuracy:** **98.44%** (**4,922 / 5,000** correct) · **Test Loss:** `0.0505`
- **Final Epoch Train / Val Accuracy:** `98.72%` / `98.60%`

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| **Normal** | `98.5%` | `94.7%` | `96.6%` | `1,000` |
| **Short-Circuit** | `99.8%` | `99.4%` | `99.6%` | `1,000` |
| **Degradation** | `99.4%` | `99.7%` | `99.6%` | `1,000` |
| **Open-Circuit** | `99.9%` | `100.0%` | `100.0%` | `1,000` |
| **Shadowing** | `94.7%` | `98.4%` | `96.5%` | `1,000` |
| **Macro Avg** | **`98.5%`** | **`98.4%`** | **`98.4%`** | **`5,000`** |

### Confusion Matrix (Rows: Actual · Columns: Predicted)

| Actual \ Predicted | Normal | Short-Circuit | Degradation | Open-Circuit | Shadowing |
|---|---|---|---|---|---|
| **Normal** | **947** | `0` | `0` | `0` | `53` |
| **Short-Circuit** | `0` | **994** | `6` | `0` | `0` |
| **Degradation** | `0` | `0` | **997** | `1` | `2` |
| **Open-Circuit** | `0` | `0` | `0` | **1000** | `0` |
| **Shadowing** | `14` | `2` | `0` | `0` | **984** |

> **Error Analysis:** **67 of 78** misclassifications (`85.9%` of all errors) occur between **Normal** and **Shadowing** (`53` Normal → Shadowing, `14` Shadowing → Normal), where mild partial shading produces low-irradiance electrical signatures close to normal low-light operation.

![Confusion Matrix](docs/confusion_matrix.png)

### Benchmark vs. Classical ML (Identical Scaled Split)

| Model | Test Accuracy | Macro F1 | Train Time |
|---|---|---|---|
| **XGBoost** (`n_estimators=200`) | **99.52%** | **0.9952** | `1.04 s` |
| **Random Forest** (`n_estimators=200`) | `99.36%` | `0.9936` | `1.01 s` |
| **Decision Tree** | `99.00%` | `0.9900` | `0.14 s` |
| **ANN (this work)** | **`98.44%`** | **`0.9844`** | `12.31 s` |
| **SVM** (RBF) | `97.92%` | `0.9792` | `0.93 s` |
| **Logistic Regression** | `94.22%` | `0.9415` | `0.40 s` |

![Model Comparison](docs/model_comparison.png)

**Key Engineering Insights:**
1. **Tree ensembles outperform the MLP on 6-feature tabular data:** `XGBoost` (`99.52%`) and `Random Forest` (`99.36%`) achieve higher accuracy and train ~12× faster than the ANN (`12.31 s`).
2. **Feature importance (`Random Forest`):** `vdc2` (`0.300`) and `idc2` (`0.208`) carry the highest discriminative weight, followed by `irr` (`0.189`), `idc1` (`0.157`), `vdc1` (`0.077`), and `pvt` (`0.069`).
3. **Domain feature engineering:** Adding string power (`p1 = vdc1*idc1`, `p2 = vdc2*idc2`), current ratio (`i_ratio`), and voltage delta (`v_diff = vdc1 - vdc2`) raises Random Forest accuracy from `99.36%` to `99.62%`.

---

## Installation & Usage

### Prerequisites
- **Python 3.11 or 3.12** recommended locally (`requirements.txt` also supports Python `3.14` on Streamlit Cloud via environment markers).

### 1. Run the Streamlit Dashboard (Inference Only)
```bash
git clone https://github.com/ninjanavya/pv-fault-detection.git
cd pv-fault-detection

python -m venv .venv
.venv\Scripts\activate          # Windows (Linux/macOS: source .venv/bin/activate)

pip install -r requirements.txt
streamlit run app.py
```
Open **http://localhost:8501** in your browser (or use the live deployed app at **https://pv-fault-detection-dpj49atcaxkqhgmahgjxjo.streamlit.app**).

### 2. Run CLI Inference & Automated Tests
```bash
pip install -r requirements-train.txt
python predict.py
pytest -v
```
The test suite (`16` tests across [tests/test_pv_fault.py](tests/test_pv_fault.py) and [tests/test_app.py](tests/test_app.py)) verifies input validation, model/scaler shapes (`6 → 5`, `837` params), `15/15` predictions on `samples.csv`, `README.md` ↔ `results.txt` metric synchronization, batch CSV inference, session history, and Streamlit UI flows via `AppTest`.

### 3. Reproduce Training & Benchmarks (Optional)
Requires placing `dataset_elec.mat` and `dataset_amb.mat` in the repository root:
```bash
python main.py
```
This regenerates `solar_pv_ann.keras`, `solar_pv_scaler.pkl`, `samples.csv`, and `results.txt`.

---

## Repository Layout

```text
├── app.py                     # 4-tab Streamlit dashboard (Predict, Batch CSV, Performance, How It Works)
├── pv_fault.py                # Shared constants, bounds validation, inference, and results.txt parser
├── predict.py                 # CLI single-sample inference entry point
├── main.py                    # Training, evaluation, ablation, and classical ML benchmark pipeline
├── tests/
│   ├── test_pv_fault.py       # Validation, batch/single contract, and metrics-sync tests
│   └── test_app.py            # Streamlit AppTest UI smoke, history, and batch tests
├── docs/                      # Dashboard screenshot and evaluation plots
├── .github/workflows/ci.yml   # GitHub Actions CI (ruff + pytest on Python 3.12)
├── pyproject.toml             # pytest (testpaths = ["tests"]) and ruff configuration
├── requirements.txt           # Runtime / Streamlit Cloud dependencies
├── requirements-train.txt     # Full training, experiment, linting, and testing dependencies
├── samples.csv                # 15 sample rows (3 per class) for demo loading
├── solar_pv_ann.keras         # Trained Keras ANN artifact (837 parameters)
├── solar_pv_scaler.pkl        # Fitted StandardScaler artifact
├── results.txt                # Verified training & benchmark log
└── LICENSE                    # MIT License
```

---

## Limitations & Future Scope

### Current Limitations
- **Balanced vs. field class prevalence:** Evaluation uses a balanced `5,000`-row test set (`1,000`/class), whereas raw plant data is `84.65%` Normal and `0.44%` Short-Circuit/Open-Circuit. Under real prevalence, Normal → Shadowing misclassifications (`5.3%` on balanced data) would generate substantially more false alarms.
- **Balancing before splitting:** `main.py` samples `5,000` rows per class prior to `train_test_split` (verified `0` duplicate/overlapping rows at `n=5,000`, though splitting before resampling training data only is stricter).
- **Random row split on sensor stream:** Without timestamp or site identifiers in the `.mat` files, adjacent operating points may correlate across train and test partitions.
- **Demo sample provenance:** `samples.csv` is drawn from `balanced_df` rather than strictly from the held-out `X_test` split.
- **Uncalibrated softmax scores:** Displayed "Softmax Score (%)" values are raw softmax outputs, not calibrated probabilities.

### Future Scope
- **Leakage-proof & prevalence-aware evaluation:** Split chronologically or by session before resampling training data only, and evaluate on an imbalanced natural-prevalence holdout using PR-AUC.
- **Model promotion & calibration:** Export the top-performing `XGBoost` model (`99.52%`) alongside calibrated probability estimates (temperature scaling / isotonic regression).
- **Explainability & edge deployment:** Integrate SHAP feature attributions per prediction and export quantized TensorFlow Lite / ONNX models for real-time IoT inverter monitoring.
