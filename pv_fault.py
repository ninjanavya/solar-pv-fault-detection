"""Shared domain constants, validation, inference, and metrics parsing for Solar PV Fault Detection."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from pv_evaluation import ENGINEERED_FEATURES, add_engineered_features

# Configure local caches before importing TensorFlow to avoid permission issues on restricted hosts.
BASE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("KERAS_HOME", str(BASE_DIR / ".keras"))
os.environ.setdefault("MPLCONFIGDIR", str(BASE_DIR / ".cache" / "matplotlib"))
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import tensorflow as tf

CLASS_NAMES = [
    "Normal",
    "Short-Circuit",
    "Degradation",
    "Open-Circuit",
    "Shadowing",
]

FEATURES = ["irr", "pvt", "idc1", "idc2", "vdc1", "vdc2"]

FEATURE_LABELS = {
    "irr": "irr – Irradiance (W/m²)",
    "pvt": "pvt – PV Temperature (°C)",
    "idc1": "idc1 – DC Current 1 (A)",
    "idc2": "idc2 – DC Current 2 (A)",
    "vdc1": "vdc1 – DC Voltage 1 (V)",
    "vdc2": "vdc2 – DC Voltage 2 (V)",
}

# Hard physical sanity bounds (min_valid, max_valid) and typical operating ranges (min_typ, max_typ).
# Observed dataset bounds allow minor zero-offset noise (e.g. irr down to -0.0381 W/m²).
FEATURE_BOUNDS: dict[str, tuple[float, float, float, float]] = {
    "irr": (-5.0, 2000.0, 0.0, 1500.0),
    "pvt": (-40.0, 120.0, -10.0, 90.0),
    "idc1": (-1.0, 50.0, 0.0, 15.0),
    "idc2": (-1.0, 50.0, 0.0, 15.0),
    "vdc1": (-5.0, 1000.0, 0.0, 450.0),
    "vdc2": (-5.0, 1000.0, 0.0, 450.0),
}

DEFAULT_VALUES = {
    "irr": 955.724,
    "pvt": 46.0895,
    "idc1": 9.1298,
    "idc2": 8.7981,
    "vdc1": 259.089,
    "vdc2": 201.761,
}

CLASS_META = {
    "Normal": (
        "#1a7a4a",
        "✅",
        "The panel is operating within expected parameters.",
        "No action needed — continue routine monitoring.",
    ),
    "Short-Circuit": (
        "#c0392b",
        "⚡",
        "A short circuit has been detected across a string or module.",
        "Isolate the affected string immediately and inspect wiring.",
    ),
    "Degradation": (
        "#d35400",
        "📉",
        "Panel efficiency has gradually declined below normal levels.",
        "Schedule an inspection; consider cleaning or replacement.",
    ),
    "Open-Circuit": (
        "#6c3483",
        "🔌",
        "An open-circuit break is preventing current from flowing.",
        "Check connectors, fuses, and junction-box terminations.",
    ),
    "Shadowing": (
        "#b7950b",
        "🌥️",
        "Partial or full shading is reducing power output.",
        "Remove obstructions or add bypass diodes if recurring.",
    ),
}


@dataclass(frozen=True)
class PredictionResult:
    """Structured inference output for a single PV sensor reading."""

    predicted_class: str
    class_index: int
    confidence_pct: float
    probabilities: np.ndarray


V3_MODEL_FILENAME = "solar_pv_ann_v3_engineered.keras"
V3_SCALER_FILENAME = "solar_pv_scaler_v3_engineered.pkl"


def load_assets(
    base_dir: Path | str = BASE_DIR,
    model_filename: str = "solar_pv_ann.keras",
    scaler_filename: str = "solar_pv_scaler.pkl",
) -> tuple[Any, Any]:
    """Load a trained Keras model and fitted StandardScaler from disk."""
    root = Path(base_dir)
    model_path = root / model_filename
    scaler_path = root / scaler_filename
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not scaler_path.exists():
        raise FileNotFoundError(f"Scaler file not found: {scaler_path}")
    model = tf.keras.models.load_model(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler


def load_v3_assets(base_dir: Path | str = BASE_DIR) -> tuple[Any, Any]:
    """Load the Phase 3 11-feature engineered ANN and scaler artifacts."""
    return load_assets(
        base_dir=base_dir,
        model_filename=V3_MODEL_FILENAME,
        scaler_filename=V3_SCALER_FILENAME,
    )


def _prepare_model_input_df(base_df: pd.DataFrame, scaler: Any) -> pd.DataFrame:
    """Align validated 6-feature rows to either the 6-feature or 11-feature scaler contract."""
    feature_names = list(getattr(scaler, "feature_names_in_", []))
    n_features = getattr(scaler, "n_features_in_", len(feature_names) or len(FEATURES))

    if feature_names == ENGINEERED_FEATURES or n_features == len(ENGINEERED_FEATURES):
        if feature_names and feature_names != ENGINEERED_FEATURES:
            raise ValueError(
                f"Scaler feature order {feature_names} does not match {ENGINEERED_FEATURES}."
            )
        return add_engineered_features(base_df)[ENGINEERED_FEATURES]

    if n_features == len(FEATURES) and (not feature_names or feature_names == FEATURES):
        return base_df[FEATURES]

    raise ValueError(
        f"Unsupported scaler feature contract: n_features_in_={n_features}, "
        f"feature_names_in_={feature_names}."
    )


def _run_model(model: Any, scaled: np.ndarray) -> np.ndarray:
    """Run forward inference with minimal overhead while supporting mock models."""
    if callable(model) and hasattr(model, "layers"):
        return np.asarray(model(scaled, training=False))
    return np.asarray(model.predict(scaled, verbose=0))


def validate_sensor_inputs(values: dict[str, float] | list[float]) -> list[str]:
    """Validate 6 sensor values; raise ValueError on invalid data and return out-of-typical-range warnings."""
    if isinstance(values, dict):
        missing = [f for f in FEATURES if f not in values]
        if missing:
            raise ValueError(f"Missing sensor feature(s): {', '.join(missing)}")
        ordered = [values[f] for f in FEATURES]
    else:
        if len(values) != len(FEATURES):
            raise ValueError(f"Expected {len(FEATURES)} features, got {len(values)}")
        ordered = list(values)

    warnings: list[str] = []
    for feat, raw_val in zip(FEATURES, ordered):
        try:
            val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Feature '{feat}' must be numeric, got {raw_val!r}") from exc
        if not math.isfinite(val):
            raise ValueError(f"Feature '{feat}' must be finite, got {raw_val!r}")

        min_valid, max_valid, min_typ, max_typ = FEATURE_BOUNDS[feat]
        if val < min_valid or val > max_valid:
            raise ValueError(
                f"Feature '{feat}'={val} is outside physical bounds [{min_valid}, {max_valid}]."
            )
        if val < min_typ or val > max_typ:
            warnings.append(
                f"'{feat}' ({val:.3f}) is outside typical operating range [{min_typ}, {max_typ}]; "
                "extrapolation may reduce reliability."
            )
    return warnings


def predict_fault(model: Any, scaler: Any, values: dict[str, float] | list[float]) -> PredictionResult:
    """Validate, scale, and classify a single 6-feature PV observation."""
    validate_sensor_inputs(values)
    ordered = [float(values[f]) for f in FEATURES] if isinstance(values, dict) else [float(v) for v in values]

    input_df = _prepare_model_input_df(pd.DataFrame([ordered], columns=FEATURES), scaler)
    scaled = scaler.transform(input_df)
    probs = _run_model(model, scaled)[0]

    idx = int(np.argmax(probs))
    return PredictionResult(
        predicted_class=CLASS_NAMES[idx],
        class_index=idx,
        confidence_pct=float(probs[idx]) * 100.0,
        probabilities=probs,
    )


def predict_batch(
    model: Any,
    scaler: Any,
    df: pd.DataFrame,
    max_rows: int = 10000,
) -> tuple[pd.DataFrame, list[str]]:
    """Validate and classify a DataFrame of PV sensor readings in batch."""
    if df.empty:
        raise ValueError("Uploaded CSV contains no rows.")
    if len(df) > max_rows:
        raise ValueError(f"Batch exceeds maximum allowed size of {max_rows:,} rows (got {len(df):,}).")

    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required column(s): {', '.join(missing)}. "
            f"Expected columns: {', '.join(FEATURES)}"
        )

    clean_features = pd.DataFrame(index=df.index)
    range_warnings: list[str] = []

    for feat in FEATURES:
        numeric_col = pd.to_numeric(df[feat], errors="coerce")
        non_finite_mask = ~np.isfinite(numeric_col.to_numpy(dtype=float))
        if non_finite_mask.any():
            bad_rows = [int(i) + 1 for i in np.flatnonzero(non_finite_mask)[:5]]
            raise ValueError(
                f"Column '{feat}' contains non-numeric or non-finite values at row(s): {bad_rows}."
            )

        min_valid, max_valid, min_typ, max_typ = FEATURE_BOUNDS[feat]
        invalid_mask = (numeric_col < min_valid) | (numeric_col > max_valid)
        if invalid_mask.any():
            bad_rows = [int(i) + 1 for i in np.flatnonzero(invalid_mask.to_numpy())[:5]]
            raise ValueError(
                f"Column '{feat}' has values outside physical bounds [{min_valid}, {max_valid}] "
                f"at row(s): {bad_rows}."
            )

        typ_outlier_count = int(((numeric_col < min_typ) | (numeric_col > max_typ)).sum())
        if typ_outlier_count > 0:
            range_warnings.append(
                f"{typ_outlier_count} row(s) have '{feat}' outside typical range [{min_typ}, {max_typ}]."
            )

        clean_features[feat] = numeric_col.astype(float)

    model_input_df = _prepare_model_input_df(clean_features[FEATURES], scaler)
    scaled = scaler.transform(model_input_df)
    probs = _run_model(model, scaled)
    pred_indices = np.argmax(probs, axis=1)
    confidences = np.max(probs, axis=1) * 100.0

    out = clean_features.copy()
    out["predicted_class"] = [CLASS_NAMES[int(i)] for i in pred_indices]
    out["confidence_pct"] = np.round(confidences, 2)
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        out[f"prob_{cls_name}"] = np.round(probs[:, cls_idx] * 100.0, 2)

    if "f_nv" in df.columns:
        label_series = pd.to_numeric(df["f_nv"], errors="coerce")
        valid_labels = label_series.notna() & label_series.isin(range(len(CLASS_NAMES)))
        if valid_labels.all():
            true_classes = [CLASS_NAMES[int(v)] for v in label_series.astype(int)]
            out["true_class"] = true_classes
            out["match"] = out["predicted_class"] == out["true_class"]

    return out, range_warnings


def load_evaluation_summary(results_path: Path | str = BASE_DIR / "results.txt") -> dict[str, Any]:
    """Parse exact evaluation metrics from results.txt so UI and tests stay synced with training output."""
    text = Path(results_path).read_text(encoding="utf-8")

    acc_match = re.search(
        r"FINAL ANN test accuracy:\s*([0-9.]+)\s*\|\s*test loss:\s*([0-9.]+)", text
    )
    if not acc_match:
        raise ValueError("Could not parse ANN test accuracy from results.txt")
    test_accuracy = float(acc_match.group(1))
    test_loss = float(acc_match.group(2))

    train_val_match = re.search(
        r"Final train acc:\s*([0-9.]+)\s*\|\s*final val acc:\s*([0-9.]+)", text
    )
    final_train_acc = float(train_val_match.group(1)) if train_val_match else None
    final_val_acc = float(train_val_match.group(2)) if train_val_match else None

    per_class: dict[str, tuple[float, float, float, int]] = {}
    for cls in CLASS_NAMES:
        m = re.search(
            rf"^\s*{re.escape(cls)}\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+(\d+)\s*$",
            text,
            re.MULTILINE,
        )
        if not m:
            raise ValueError(f"Could not parse classification report row for '{cls}'")
        per_class[cls] = (
            round(float(m.group(1)) * 100, 1),
            round(float(m.group(2)) * 100, 1),
            round(float(m.group(3)) * 100, 1),
            int(m.group(4)),
        )

    cm_match = re.search(r"Confusion matrix:\s*(\[\[.*?\]\])", text, re.DOTALL)
    if not cm_match:
        raise ValueError("Could not parse confusion matrix from results.txt")
    cm_rows = [
        [int(n) for n in row.split()]
        for row in re.findall(r"\[([^\[\]]+)\]", cm_match.group(1))
    ]
    cm = np.array(cm_rows, dtype=int)
    if cm.shape != (len(CLASS_NAMES), len(CLASS_NAMES)):
        raise ValueError(f"Unexpected confusion matrix shape: {cm.shape}")

    total_samples = int(cm.sum())
    correct_samples = int(np.trace(cm))
    total_errors = total_samples - correct_samples
    normal_idx = CLASS_NAMES.index("Normal")
    shadow_idx = CLASS_NAMES.index("Shadowing")
    normal_shadow_errors = int(cm[normal_idx, shadow_idx] + cm[shadow_idx, normal_idx])

    comparison: list[dict[str, Any]] = []
    comp_block = re.search(
        r"MODEL COMPARISON:\s*\n\s*Model\s+Accuracy\s+Macro F1\s+Train seconds\s*\n(.*?)(?:\n\s*\n|\Z)",
        text,
        re.DOTALL,
    )
    if comp_block:
        for line in comp_block.group(1).strip().splitlines():
            m = re.match(r"^\s*(.+?)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s*$", line)
            if m:
                comparison.append(
                    {
                        "Model": m.group(1).strip(),
                        "Accuracy (%)": round(float(m.group(2)) * 100, 2),
                        "Macro F1": round(float(m.group(3)), 4),
                        "Train Time (s)": round(float(m.group(4)), 2),
                    }
                )

    feature_importance: dict[str, float] = {}
    fi_match = re.search(r"Random Forest feature importance:\s*\{([^}]+)\}", text)
    if fi_match:
        for feat, val in re.findall(r"'(\w+)'\s*:\s*(?:np\.float64\()?([0-9.]+)\)?", fi_match.group(1)):
            feature_importance[feat] = float(val)

    net_sizes: list[dict[str, Any]] = []
    for m in re.finditer(
        r"hidden\s+([0-9,]+)\s*\|\s*params\s+(\d+)\s*\|\s*val acc\s+([0-9.]+)\s*\|\s*test acc\s+([0-9.]+)",
        text,
    ):
        net_sizes.append(
            {
                "Hidden Layers": m.group(1),
                "Parameters": int(m.group(2)),
                "Val Accuracy (%)": round(float(m.group(3)) * 100, 2),
                "Test Accuracy (%)": round(float(m.group(4)) * 100, 2),
            }
        )

    return {
        "test_accuracy": test_accuracy,
        "test_loss": test_loss,
        "final_train_acc": final_train_acc,
        "final_val_acc": final_val_acc,
        "total_samples": total_samples,
        "correct_samples": correct_samples,
        "total_errors": total_errors,
        "normal_shadow_errors": normal_shadow_errors,
        "per_class": per_class,
        "confusion_matrix": cm,
        "comparison": comparison,
        "feature_importance": feature_importance,
        "net_sizes": net_sizes,
    }


def load_json_evaluation(eval_path: Path | str) -> dict[str, Any]:
    """Load a structured Phase 1/2/3 evaluation JSON file from disk."""
    path = Path(eval_path)
    if not path.exists():
        raise FileNotFoundError(f"Evaluation JSON not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))
