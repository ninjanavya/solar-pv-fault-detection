"""Leakage-aware solar-day block splitting and evaluation utilities for Solar PV Fault Detection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import label_binarize
from sklearn.utils import resample
from sklearn.utils.class_weight import compute_class_weight

FEATURES = ["irr", "pvt", "idc1", "idc2", "vdc1", "vdc2"]
DERIVED_FEATURES = ["v_diff", "i_diff", "p1", "p2", "p_diff"]
DIFF_FEATURES = FEATURES + ["v_diff", "i_diff"]
ENGINEERED_FEATURES = FEATURES + DERIVED_FEATURES
CLASS_NAMES = [
    "Normal",
    "Short-Circuit",
    "Degradation",
    "Open-Circuit",
    "Shadowing",
]

DARK_IRR_THRESHOLD = 5.0
MIN_DARK_LENGTH = 1000

# 16 solar days segmented at nighttime midpoints:
# - Train (10 days): 6 normal/shadowing + 1 degradation + 3 full fault-campaign days
# - Val   (3 days):  1 normal/shadowing + 1 degradation + 1 full fault-campaign day
# - Test  (3 days):  2 normal/shadowing + 1 full fault-campaign day (final chronological day 15)
DEFAULT_TRAIN_DAYS = (0, 1, 2, 3, 4, 5, 8, 11, 12, 13)
DEFAULT_VAL_DAYS = (6, 9, 14)
DEFAULT_TEST_DAYS = (7, 10, 15)
NON_TEST_DAYS = (0, 1, 2, 3, 4, 5, 6, 8, 9, 11, 12, 13, 14)
CV_4FOLD_VAL_DAYS: dict[str, tuple[int, ...]] = {
    "fold_1": (0, 8, 11),
    "fold_2": (1, 4, 6, 12),
    "fold_3": (2, 5, 13),
    "fold_4": (3, 9, 14),
}


def load_raw_dataframe(
    elec_path: Path | str = "dataset_elec.mat",
    amb_path: Path | str = "dataset_amb.mat",
) -> pd.DataFrame:
    """Load and merge raw MATLAB electrical and ambient sensor files."""
    import scipy.io

    data_elec = scipy.io.loadmat(str(elec_path))
    data_amb = scipy.io.loadmat(str(amb_path))
    return pd.DataFrame(
        {
            "irr": data_amb["irr"].flatten().astype(np.float64),
            "pvt": data_amb["pvt"].flatten().astype(np.float64),
            "idc1": data_elec["idc1"].flatten().astype(np.float64),
            "idc2": data_elec["idc2"].flatten().astype(np.float64),
            "vdc1": data_elec["vdc1"].flatten().astype(np.float64),
            "vdc2": data_elec["vdc2"].flatten().astype(np.float64),
            "f_nv": data_amb["f_nv"].flatten().astype(int),
        }
    )


def segment_solar_days(
    df: pd.DataFrame,
    irr_threshold: float = DARK_IRR_THRESHOLD,
    min_dark_len: int = MIN_DARK_LENGTH,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Segment a sequential PV sensor stream into solar days at nighttime irradiance midpoints."""
    irr = df["irr"].to_numpy()
    labels = df["f_nv"].to_numpy()
    n = len(df)
    if n == 0:
        raise ValueError("Cannot segment an empty DataFrame.")

    is_dark = (irr < irr_threshold).astype(int)
    change_idx = np.where(is_dark[1:] != is_dark[:-1])[0] + 1
    starts = np.r_[0, change_idx]
    ends = np.r_[change_idx - 1, n - 1]
    states = is_dark[starts]

    dark_stretches = [
        (int(s), int(e))
        for s, e, st in zip(starts, ends, states)
        if st == 1 and (e - s + 1) >= min_dark_len
    ]
    # Exclude leading/trailing partial nights that touch the start or end of the recording.
    internal_dark = [(s, e) for s, e in dark_stretches if s > 0 and e < n - 1]
    if not internal_dark:
        raise ValueError("No internal nighttime dark stretches found to segment solar days.")

    midpoints = [(s + e) // 2 for s, e in internal_dark]
    boundaries = [0, *midpoints, n]

    day_ids = np.empty(n, dtype=int)
    day_summaries: list[dict[str, Any]] = []
    for day_idx in range(len(boundaries) - 1):
        start_i, end_i = boundaries[day_idx], boundaries[day_idx + 1]
        day_ids[start_i:end_i] = day_idx
        counts = np.bincount(labels[start_i:end_i], minlength=len(CLASS_NAMES))
        left_buf = (
            (internal_dark[day_idx - 1][1] - boundaries[day_idx] + 1)
            if day_idx > 0
            else None
        )
        right_buf = (
            (boundaries[day_idx + 1] - internal_dark[day_idx][0])
            if day_idx < len(internal_dark)
            else None
        )
        day_summaries.append(
            {
                "day": day_idx,
                "start_idx": int(start_i),
                "end_idx": int(end_i - 1),
                "rows": int(end_i - start_i),
                "left_night_buffer_rows": int(left_buf) if left_buf is not None else None,
                "right_night_buffer_rows": int(right_buf) if right_buf is not None else None,
                "class_counts": {CLASS_NAMES[c]: int(counts[c]) for c in range(len(CLASS_NAMES))},
            }
        )

    return day_ids, day_summaries


def _class_distribution(y: pd.Series | np.ndarray) -> dict[str, Any]:
    arr = np.asarray(y, dtype=int)
    total = len(arr)
    counts = np.bincount(arr, minlength=len(CLASS_NAMES))
    return {
        "total_rows": total,
        "counts": {CLASS_NAMES[c]: int(counts[c]) for c in range(len(CLASS_NAMES))},
        "shares_pct": {
            CLASS_NAMES[c]: round(float(counts[c]) / total * 100.0, 4) if total else 0.0
            for c in range(len(CLASS_NAMES))
        },
    }


def split_by_solar_days(
    df: pd.DataFrame,
    day_ids: np.ndarray,
    day_summaries: list[dict[str, Any]],
    train_days: tuple[int, ...] = DEFAULT_TRAIN_DAYS,
    val_days: tuple[int, ...] = DEFAULT_VAL_DAYS,
    test_days: tuple[int, ...] = DEFAULT_TEST_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split raw dataset by whole solar-day blocks before any resampling."""
    all_assigned = list(train_days) + list(val_days) + list(test_days)
    if len(all_assigned) != len(set(all_assigned)):
        raise ValueError("Day assignments across train, val, and test must be disjoint.")

    unique_days = set(np.unique(day_ids).tolist())
    if set(all_assigned) != unique_days:
        raise ValueError(
            f"Assigned days {sorted(all_assigned)} do not match segmented days {sorted(unique_days)}."
        )

    train_df = df[np.isin(day_ids, train_days)].copy()
    val_df = df[np.isin(day_ids, val_days)].copy()
    test_df = df[np.isin(day_ids, test_days)].copy()

    # Verify zero index overlap and zero adjacent daytime/active rows crossing boundaries.
    idx_train = set(train_df.index.tolist())
    idx_val = set(val_df.index.tolist())
    idx_test = set(test_df.index.tolist())
    if (idx_train & idx_val) or (idx_train & idx_test) or (idx_val & idx_test):
        raise AssertionError("Row index overlap detected across splits.")

    for split_name, sub in (("train", train_df), ("val", val_df), ("test", test_df)):
        present_classes = set(sub["f_nv"].unique().tolist())
        if present_classes != set(range(len(CLASS_NAMES))):
            missing = sorted(set(range(len(CLASS_NAMES))) - present_classes)
            raise ValueError(f"Split '{split_name}' is missing class indices: {missing}")

    # Verify minimum daytime separation across adjacent day boundaries
    split_of_day = {
        **{d: "train" for d in train_days},
        **{d: "val" for d in val_days},
        **{d: "test" for d in test_days},
    }
    cross_split_night_buffers: list[int] = []
    for d in range(len(day_summaries) - 1):
        if split_of_day[d] != split_of_day[d + 1]:
            buf = (day_summaries[d]["right_night_buffer_rows"] or 0) + (
                day_summaries[d + 1]["left_night_buffer_rows"] or 0
            )
            cross_split_night_buffers.append(int(buf))

    split_metadata = {
        "strategy": "nighttime_midpoint_solar_day_block_split",
        "num_solar_days": len(day_summaries),
        "irr_threshold_wm2": DARK_IRR_THRESHOLD,
        "min_dark_stretch_rows": MIN_DARK_LENGTH,
        "train_days": list(train_days),
        "val_days": list(val_days),
        "test_days": list(test_days),
        "overlapping_rows_across_splits": 0,
        "cross_split_day_transitions": len(cross_split_night_buffers),
        "min_cross_split_night_buffer_rows": (
            min(cross_split_night_buffers) if cross_split_night_buffers else 0
        ),
        "day_summaries": day_summaries,
        "distributions": {
            "raw_full": _class_distribution(df["f_nv"]),
            "train_natural": _class_distribution(train_df["f_nv"]),
            "val_natural": _class_distribution(val_df["f_nv"]),
            "test_natural": _class_distribution(test_df["f_nv"]),
        },
    }
    return train_df, val_df, test_df, split_metadata


def prepare_training_balancing(
    train_df: pd.DataFrame,
    max_per_class: int | None = 15000,
    seed: int = 42,
    per_class_caps: dict[int, int] | None = None,
    class_weight_power: float = 1.0,
) -> tuple[pd.DataFrame, dict[int, float], dict[str, Any]]:
    """Apply optional majority capping (without replacement) and class weights strictly to training data."""
    parts = []
    for cls_idx in range(len(CLASS_NAMES)):
        cls_df = train_df[train_df["f_nv"] == cls_idx]
        cap = per_class_caps.get(cls_idx, max_per_class) if per_class_caps else max_per_class
        if cap is not None and len(cls_df) > cap:
            cls_df = resample(
                cls_df,
                n_samples=cap,
                replace=False,
                random_state=seed,
            )
        parts.append(cls_df)

    balanced_train_df = pd.concat(parts).sample(frac=1, random_state=seed)
    y_arr = balanced_train_df["f_nv"].to_numpy(dtype=int)
    classes = np.arange(len(CLASS_NAMES))
    weights_arr = compute_class_weight(class_weight="balanced", classes=classes, y=y_arr)
    if class_weight_power != 1.0:
        weights_arr = np.power(weights_arr, class_weight_power)
        weights_arr = weights_arr / np.mean(weights_arr)
    class_weights = {int(c): round(float(w), 6) for c, w in zip(classes, weights_arr)}

    info = {
        "applied_to": "train_only",
        "max_per_class_cap": max_per_class,
        "per_class_caps": (
            {CLASS_NAMES[k]: v for k, v in per_class_caps.items()} if per_class_caps else None
        ),
        "class_weight_power": class_weight_power,
        "replace": False,
        "seed": seed,
        "before_counts": _class_distribution(train_df["f_nv"])["counts"],
        "after_counts": _class_distribution(balanced_train_df["f_nv"])["counts"],
        "total_training_rows_after": len(balanced_train_df),
        "duplicate_rows_after": int(balanced_train_df.duplicated().sum()),
        "class_weights": {CLASS_NAMES[c]: class_weights[c] for c in classes},
    }
    return balanced_train_df, class_weights, info


def find_legacy_train_indices(df: pd.DataFrame, seed: int = 42) -> pd.Index:
    """Reconstruct exact row indices used as X_train in the legacy main.py random split."""
    from sklearn.model_selection import train_test_split

    parts = [
        resample(
            df[df["f_nv"] == c],
            n_samples=5000,
            replace=len(df[df["f_nv"] == c]) < 5000,
            random_state=seed,
        )
        for c in range(len(CLASS_NAMES))
    ]
    balanced_df = pd.concat(parts).sample(frac=1, random_state=seed)
    train_idx, _ = train_test_split(
        balanced_df.index,
        test_size=0.20,
        random_state=seed,
        stratify=balanced_df["f_nv"],
    )
    return pd.Index(train_idx)


def compute_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    loss_value: float | None = None,
) -> dict[str, Any]:
    """Compute accuracy, confusion matrix, per-class P/R/F1, macro F1, and PR-AUC."""
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=np.float64)
    y_pred = np.argmax(probs, axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    y_bin = label_binarize(y_true, classes=list(range(len(CLASS_NAMES))))
    per_class: dict[str, dict[str, Any]] = {}
    pr_aucs: list[float] = []
    supports: list[int] = []

    for c_idx, c_name in enumerate(CLASS_NAMES):
        stats = report[c_name]
        support = int(stats["support"])
        pr_auc = float(average_precision_score(y_bin[:, c_idx], probs[:, c_idx]))
        pr_aucs.append(pr_auc)
        supports.append(support)
        per_class[c_name] = {
            "class_id": c_idx,
            "precision": round(float(stats["precision"]), 6),
            "recall": round(float(stats["recall"]), 6),
            "f1": round(float(stats["f1-score"]), 6),
            "pr_auc": round(pr_auc, 6),
            "support": support,
        }

    macro_pr_auc = float(np.mean(pr_aucs))
    weighted_pr_auc = float(np.average(pr_aucs, weights=supports)) if sum(supports) > 0 else 0.0

    cm_list = cm.tolist()
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.where(row_sums > 0, cm / np.maximum(row_sums, 1), 0.0)

    normal_idx = CLASS_NAMES.index("Normal")
    shadow_idx = CLASS_NAMES.index("Shadowing")
    normal_to_shadow = int(cm[normal_idx, shadow_idx])
    shadow_to_normal = int(cm[shadow_idx, normal_idx])
    total_errors = int(len(y_true) - np.trace(cm))

    out: dict[str, Any] = {
        "samples": len(y_true),
        "correct": int(np.trace(cm)),
        "total_errors": total_errors,
        "accuracy": round(acc, 6),
        "macro_precision": round(float(prec_macro), 6),
        "macro_recall": round(float(rec_macro), 6),
        "macro_f1": round(float(f1_macro), 6),
        "macro_pr_auc": round(macro_pr_auc, 6),
        "weighted_precision": round(float(prec_weighted), 6),
        "weighted_recall": round(float(rec_weighted), 6),
        "weighted_f1": round(float(f1_weighted), 6),
        "weighted_pr_auc": round(weighted_pr_auc, 6),
        "normal_shadow_errors": {
            "normal_to_shadowing": normal_to_shadow,
            "shadowing_to_normal": shadow_to_normal,
            "combined": normal_to_shadow + shadow_to_normal,
        },
        "per_class": per_class,
        "confusion_matrix": {
            "labels": CLASS_NAMES,
            "counts": cm_list,
            "row_normalized": np.round(cm_norm, 6).tolist(),
        },
    }
    if loss_value is not None:
        out["sparse_categorical_crossentropy_loss"] = round(float(loss_value), 6)
    return out


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute row-wise inter-string derived features in deterministic column order."""
    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        raise ValueError(f"Missing required base feature(s): {', '.join(missing)}")

    out = df.copy()
    for feat in FEATURES:
        numeric_col = pd.to_numeric(out[feat], errors="coerce")
        arr = numeric_col.to_numpy(dtype=np.float64)
        if not np.isfinite(arr).all():
            raise ValueError(f"Feature '{feat}' contains non-numeric, NaN, or Inf values.")
        out[feat] = arr

    out["v_diff"] = out["vdc1"] - out["vdc2"]
    out["i_diff"] = out["idc1"] - out["idc2"]
    out["p1"] = out["idc1"] * out["vdc1"]
    out["p2"] = out["idc2"] * out["vdc2"]
    out["p_diff"] = out["p1"] - out["p2"]

    extra_cols = [c for c in out.columns if c not in ENGINEERED_FEATURES]
    return out[ENGINEERED_FEATURES + extra_cols]


def evaluate_keras_model(
    model: Any,
    scaler: Any,
    eval_df: pd.DataFrame,
    batch_size: int = 8192,
    feature_cols: list[str] | tuple[str, ...] = FEATURES,
) -> dict[str, Any]:
    """Scale features with a fitted scaler and compute full metrics for a Keras classifier."""
    import tensorflow as tf

    x_scaled = scaler.transform(eval_df[list(feature_cols)])
    y_true = eval_df["f_nv"].to_numpy(dtype=int)
    probs = model.predict(x_scaled, batch_size=batch_size, verbose=0)
    loss_tensor = tf.keras.losses.sparse_categorical_crossentropy(y_true, probs)
    mean_loss = float(np.mean(loss_tensor.numpy()))
    return compute_classification_metrics(y_true, probs, loss_value=mean_loss)


def build_4fold_splits(
    df: pd.DataFrame,
    day_ids: np.ndarray,
    folds: dict[str, tuple[int, ...]] = CV_4FOLD_VAL_DAYS,
    allowed_days: tuple[int, ...] = NON_TEST_DAYS,
) -> list[dict[str, Any]]:
    """Build leakage-free 4-fold solar-day CV splits strictly excluding held-out test days."""
    if set(allowed_days) & set(DEFAULT_TEST_DAYS):
        raise ValueError("allowed_days must not overlap with held-out DEFAULT_TEST_DAYS.")

    present_days = set(np.unique(day_ids).tolist())
    if present_days & set(DEFAULT_TEST_DAYS):
        raise ValueError("Input day_ids contain held-out test days; drop test rows before CV.")
    if not set(allowed_days).issubset(present_days):
        raise ValueError(f"Missing expected non-test days: {sorted(set(allowed_days) - present_days)}")

    all_val_days = [d for vdays in folds.values() for d in vdays]
    if len(all_val_days) != len(set(all_val_days)) or set(all_val_days) != set(allowed_days):
        raise ValueError("Fold validation days must form an exact disjoint partition of allowed_days.")

    splits: list[dict[str, Any]] = []
    for fold_name, val_days in folds.items():
        train_days = tuple(d for d in allowed_days if d not in val_days)
        val_mask = np.isin(day_ids, val_days)
        train_mask = np.isin(day_ids, train_days)

        train_df = df.loc[train_mask].copy()
        val_df = df.loc[val_mask].copy()
        if set(train_df.index) & set(val_df.index):
            raise AssertionError(f"Row index overlap detected in {fold_name}.")

        for split_label, sub in (("train", train_df), ("val", val_df)):
            present_cls = set(sub["f_nv"].unique().tolist())
            if present_cls != set(range(len(CLASS_NAMES))):
                missing = sorted(set(range(len(CLASS_NAMES))) - present_cls)
                raise ValueError(f"{fold_name} {split_label} missing classes: {missing}")

        splits.append(
            {
                "fold_name": fold_name,
                "train_days": train_days,
                "val_days": val_days,
                "train_df": train_df,
                "val_df": val_df,
                "train_day_ids": day_ids[train_mask],
                "val_day_ids": day_ids[val_mask],
            }
        )
    return splits


def aggregate_cv_metrics(fold_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-fold confusion matrices and summary metrics into pooled and mean/std views."""
    if not fold_metrics:
        raise ValueError("fold_metrics must not be empty.")

    n_classes = len(CLASS_NAMES)
    pooled_cm = np.zeros((n_classes, n_classes), dtype=int)
    accs: list[float] = []
    macro_f1s: list[float] = []
    macro_pr_aucs: list[float] = []
    norm_shad_fas: list[int] = []

    for fm in fold_metrics:
        cm = np.asarray(fm["confusion_matrix"]["counts"], dtype=int)
        if cm.shape != (n_classes, n_classes):
            raise ValueError(f"Unexpected confusion matrix shape: {cm.shape}")
        pooled_cm += cm
        accs.append(float(fm["accuracy"]))
        macro_f1s.append(float(fm["macro_f1"]))
        if "macro_pr_auc" in fm:
            macro_pr_aucs.append(float(fm["macro_pr_auc"]))
        norm_shad_fas.append(int(fm["normal_shadow_errors"]["normal_to_shadowing"]))

    total = int(pooled_cm.sum())
    correct = int(np.trace(pooled_cm))
    pooled_acc = float(correct / total) if total > 0 else 0.0

    per_class_pooled: dict[str, dict[str, Any]] = {}
    f1_list: list[float] = []
    p_list: list[float] = []
    r_list: list[float] = []
    for c_idx, c_name in enumerate(CLASS_NAMES):
        tp = int(pooled_cm[c_idx, c_idx])
        fp = int(pooled_cm[:, c_idx].sum() - tp)
        fn = int(pooled_cm[c_idx, :].sum() - tp)
        support = int(pooled_cm[c_idx, :].sum())
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        p_list.append(prec)
        r_list.append(rec)
        f1_list.append(f1)
        per_class_pooled[c_name] = {
            "class_id": c_idx,
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
            "support": support,
        }

    row_sums = pooled_cm.sum(axis=1, keepdims=True)
    pooled_cm_norm = np.where(row_sums > 0, pooled_cm / np.maximum(row_sums, 1), 0.0)
    normal_idx = CLASS_NAMES.index("Normal")
    shadow_idx = CLASS_NAMES.index("Shadowing")

    return {
        "num_folds": len(fold_metrics),
        "pooled_oof": {
            "samples": total,
            "correct": correct,
            "total_errors": total - correct,
            "accuracy": round(pooled_acc, 6),
            "macro_precision": round(float(np.mean(p_list)), 6),
            "macro_recall": round(float(np.mean(r_list)), 6),
            "macro_f1": round(float(np.mean(f1_list)), 6),
            "normal_shadow_errors": {
                "normal_to_shadowing": int(pooled_cm[normal_idx, shadow_idx]),
                "shadowing_to_normal": int(pooled_cm[shadow_idx, normal_idx]),
                "combined": int(pooled_cm[normal_idx, shadow_idx] + pooled_cm[shadow_idx, normal_idx]),
            },
            "per_class": per_class_pooled,
            "confusion_matrix": {
                "labels": CLASS_NAMES,
                "counts": pooled_cm.tolist(),
                "row_normalized": np.round(pooled_cm_norm, 6).tolist(),
            },
        },
        "across_folds": {
            "accuracy_mean": round(float(np.mean(accs)), 6),
            "accuracy_std": round(float(np.std(accs)), 6),
            "accuracy_min": round(float(np.min(accs)), 6),
            "accuracy_max": round(float(np.max(accs)), 6),
            "macro_f1_mean": round(float(np.mean(macro_f1s)), 6),
            "macro_f1_std": round(float(np.std(macro_f1s)), 6),
            "macro_f1_min": round(float(np.min(macro_f1s)), 6),
            "macro_f1_max": round(float(np.max(macro_f1s)), 6),
            "macro_pr_auc_mean": round(float(np.mean(macro_pr_aucs)), 6) if macro_pr_aucs else None,
            "macro_pr_auc_std": round(float(np.std(macro_pr_aucs)), 6) if macro_pr_aucs else None,
            "normal_to_shadowing_total": sum(norm_shad_fas),
            "normal_to_shadowing_mean": round(float(np.mean(norm_shad_fas)), 2),
        },
    }


def write_evaluation_json(payload: dict[str, Any], path: Path | str = "evaluation.json") -> Path:
    """Persist structured evaluation output to JSON."""
    out_path = Path(path)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path
