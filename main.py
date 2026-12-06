"""Leakage-aware Solar PV fault splitting, training, and evaluation entry point."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("KERAS_HOME", str(BASE_DIR / ".keras"))
os.environ.setdefault("MPLCONFIGDIR", str(BASE_DIR / ".cache" / "matplotlib"))
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import tensorflow as tf

from pv_evaluation import (
    CLASS_NAMES,
    CV_4FOLD_VAL_DAYS,
    DEFAULT_TEST_DAYS,
    DERIVED_FEATURES,
    DIFF_FEATURES,
    ENGINEERED_FEATURES,
    FEATURES,
    NON_TEST_DAYS,
    add_engineered_features,
    aggregate_cv_metrics,
    build_4fold_splits,
    compute_classification_metrics,
    evaluate_keras_model,
    find_legacy_train_indices,
    load_raw_dataframe,
    prepare_training_balancing,
    segment_solar_days,
    split_by_solar_days,
    write_evaluation_json,
)

SEED = 42


def build_ann(
    hidden_layers: tuple[int, ...] = (32, 16),
    learning_rate: float = 1e-3,
    input_dim: int = len(FEATURES),
) -> tf.keras.Model:
    """Build a fresh feedforward MLP from scratch for 5-class PV fault classification."""
    layers: list[tf.keras.layers.Layer] = [tf.keras.layers.Input(shape=(input_dim,))]
    for units in hidden_layers:
        layers.append(tf.keras.layers.Dense(units, activation="relu"))
    layers.append(tf.keras.layers.Dense(len(CLASS_NAMES), activation="softmax"))

    model = tf.keras.Sequential(layers)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def run_evaluate_existing(
    max_train_per_class: int | None = 15000,
    output_json: Path | str = BASE_DIR / "evaluation.json",
) -> dict[str, Any]:
    """Split raw data leakage-free, prepare train-only balancing summary, and evaluate existing ANN."""
    df = load_raw_dataframe(BASE_DIR / "dataset_elec.mat", BASE_DIR / "dataset_amb.mat")
    day_ids, day_summaries = segment_solar_days(df)
    train_df, val_df, test_df, split_metadata = split_by_solar_days(df, day_ids, day_summaries)

    _, _, train_balancing_info = prepare_training_balancing(
        train_df, max_per_class=max_train_per_class, seed=SEED
    )

    model = tf.keras.models.load_model(BASE_DIR / "solar_pv_ann.keras")
    scaler = joblib.load(BASE_DIR / "solar_pv_scaler.pkl")

    val_metrics = evaluate_keras_model(model, scaler, val_df)
    test_metrics = evaluate_keras_model(model, scaler, test_df)

    # Quantify overlap between the legacy random-split X_train and the new day-block test set.
    legacy_train_idx = find_legacy_train_indices(df, seed=SEED)
    test_overlap_mask = test_df.index.isin(legacy_train_idx)
    overlap_count = int(test_overlap_mask.sum())
    test_clean_df = test_df.loc[~test_overlap_mask]
    test_clean_metrics = evaluate_keras_model(model, scaler, test_clean_df)

    payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "mode": "evaluate_existing_ann",
        "artifacts_evaluated": {
            "model_path": "solar_pv_ann.keras",
            "scaler_path": "solar_pv_scaler.pkl",
            "trainable_params": int(model.count_params()),
            "artifacts_modified": False,
        },
        "split": split_metadata,
        "training_balancing_policy": train_balancing_info,
        "legacy_artifact_overlap_audit": {
            "legacy_x_train_total_rows": len(legacy_train_idx),
            "legacy_x_train_rows_in_new_test_set": overlap_count,
            "note": (
                "The existing solar_pv_ann.keras was previously trained on 20,000 rows sampled "
                "randomly across all 16 solar days. Both full new-test metrics and "
                "legacy-train-excluded subset metrics are reported below; full leakage-free "
                "model performance requires retraining on the new day-block train split."
            ),
        },
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_metrics_excluding_legacy_train_rows": test_clean_metrics,
    }

    write_evaluation_json(payload, output_json)
    return payload


def run_train(
    epochs: int = 40,
    batch_size: int = 256,
    model_out: Path | str = BASE_DIR / "solar_pv_ann_v2.keras",
    scaler_out: Path | str = BASE_DIR / "solar_pv_scaler_v2.pkl",
    output_json: Path | str = BASE_DIR / "evaluation_v2.json",
) -> dict[str, Any]:
    """Train a fresh ANN from scratch using only train/val for tuning and test once at the end."""
    df = load_raw_dataframe(BASE_DIR / "dataset_elec.mat", BASE_DIR / "dataset_amb.mat")
    day_ids, day_summaries = segment_solar_days(df)
    train_df, val_df, test_df, split_metadata = split_by_solar_days(df, day_ids, day_summaries)

    # Fit a completely fresh StandardScaler strictly on raw training rows only.
    scaler = StandardScaler()
    scaler.fit(train_df[FEATURES])
    x_val = scaler.transform(val_df[FEATURES])
    y_val = val_df["f_nv"].to_numpy(dtype=int)

    candidates: list[dict[str, Any]] = [
        {
            "name": "ann_32_16_equal_cap15k_full_cw",
            "hidden_layers": (32, 16),
            "max_per_class": 15000,
            "per_class_caps": None,
            "class_weight_power": 1.0,
        },
        {
            "name": "ann_32_16_prior_cap60k_sqrt_cw",
            "hidden_layers": (32, 16),
            "max_per_class": None,
            "per_class_caps": {0: 60000, 4: 15000},
            "class_weight_power": 0.5,
        },
        {
            "name": "ann_64_32_prior_cap60k_sqrt_cw",
            "hidden_layers": (64, 32),
            "max_per_class": None,
            "per_class_caps": {0: 60000, 4: 15000},
            "class_weight_power": 0.5,
        },
        {
            "name": "ann_64_32_prior_cap80k_mild_cw",
            "hidden_layers": (64, 32),
            "max_per_class": None,
            "per_class_caps": {0: 80000, 4: 20000},
            "class_weight_power": 0.35,
        },
    ]

    selection_records: list[dict[str, Any]] = []
    best_entry: dict[str, Any] | None = None
    best_model: tf.keras.Model | None = None
    best_val_metrics: dict[str, Any] | None = None
    best_bal_info: dict[str, Any] | None = None

    for idx, cfg in enumerate(candidates):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED + idx)

        bal_train_df, class_weights, bal_info = prepare_training_balancing(
            train_df,
            max_per_class=cfg["max_per_class"],
            seed=SEED,
            per_class_caps=cfg["per_class_caps"],
            class_weight_power=cfg["class_weight_power"],
        )
        x_train = scaler.transform(bal_train_df[FEATURES])
        y_train = bal_train_df["f_nv"].to_numpy(dtype=int)

        model = build_ann(hidden_layers=cfg["hidden_layers"], learning_rate=1e-3)
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=6, restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5
            ),
        ]

        t0 = time.time()
        history = model.fit(
            x_train,
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(x_val, y_val),
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=0,
        )
        train_seconds = round(time.time() - t0, 2)

        val_metrics = evaluate_keras_model(model, scaler, val_df)
        record = {
            "candidate": cfg["name"],
            "hidden_layers": list(cfg["hidden_layers"]),
            "trainable_params": int(model.count_params()),
            "class_weight_power": cfg["class_weight_power"],
            "train_rows_used": len(bal_train_df),
            "epochs_ran": len(history.history["loss"]),
            "best_val_loss_curve": round(float(np.min(history.history["val_loss"])), 6),
            "train_seconds": train_seconds,
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_macro_pr_auc": val_metrics["macro_pr_auc"],
            "val_normal_to_shadowing_errors": val_metrics["normal_shadow_errors"][
                "normal_to_shadowing"
            ],
            "val_loss": val_metrics["sparse_categorical_crossentropy_loss"],
        }
        selection_records.append(record)
        print(
            f"[{cfg['name']}] val_acc={record['val_accuracy']:.4f} "
            f"val_macro_f1={record['val_macro_f1']:.4f} "
            f"val_macro_pr_auc={record['val_macro_pr_auc']:.4f} "
            f"val_norm->shad={record['val_normal_to_shadowing_errors']}"
        )

        score_key = (
            val_metrics["macro_f1"],
            val_metrics["macro_pr_auc"],
            -val_metrics["sparse_categorical_crossentropy_loss"],
        )
        if best_entry is None or score_key > best_entry["score_key"]:
            best_entry = {"record": record, "score_key": score_key}
            best_model = model
            best_val_metrics = val_metrics
            best_bal_info = bal_info

    assert best_model is not None and best_val_metrics is not None and best_bal_info is not None

    # Evaluate the selected model EXACTLY ONCE on the untouched test set.
    test_metrics = evaluate_keras_model(best_model, scaler, test_df)

    model_path = Path(model_out)
    scaler_path = Path(scaler_out)
    best_model.save(model_path)
    joblib.dump(scaler, scaler_path)

    payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "mode": "train_new_ann_from_scratch",
        "artifacts_saved": {
            "model_path": model_path.name,
            "scaler_path": scaler_path.name,
            "evaluation_path": Path(output_json).name,
            "trainable_params": int(best_model.count_params()),
            "legacy_artifacts_preserved": [
                "solar_pv_ann.keras",
                "solar_pv_scaler.pkl",
                "samples.csv",
                "results.txt",
                "evaluation.json",
            ],
        },
        "scaler_fit_policy": {
            "fit_on": "train_df_only",
            "fit_rows": len(train_df),
            "features": FEATURES,
            "mean": [round(float(v), 6) for v in scaler.mean_],
            "scale": [round(float(v), 6) for v in scaler.scale_],
        },
        "training_config": {
            "seed": SEED,
            "epochs_max": epochs,
            "batch_size": batch_size,
            "early_stopping": {"monitor": "val_loss", "patience": 6, "restore_best_weights": True},
            "selection_criterion": "highest (val_macro_f1, val_macro_pr_auc, -val_loss) on val_df only",
            "test_set_evaluations_performed": 1,
        },
        "split": split_metadata,
        "training_balancing_policy": best_bal_info,
        "validation_model_selection": {
            "selected_candidate": best_entry["record"]["candidate"],
            "candidates": selection_records,
        },
        "validation_metrics": best_val_metrics,
        "test_metrics": test_metrics,
    }

    write_evaluation_json(payload, output_json)
    return payload


def run_train_engineered(
    epochs: int = 40,
    batch_size: int = 256,
    model_out: Path | str = BASE_DIR / "solar_pv_ann_v3_engineered.keras",
    scaler_out: Path | str = BASE_DIR / "solar_pv_scaler_v3_engineered.pkl",
    output_json: Path | str = BASE_DIR / "evaluation_v3_engineered.json",
) -> dict[str, Any]:
    """Run Phase 3 controlled feature-engineering ablation strictly on train/val (test untouched)."""
    df = load_raw_dataframe(BASE_DIR / "dataset_elec.mat", BASE_DIR / "dataset_amb.mat")
    day_ids, day_summaries = segment_solar_days(df)
    train_df, val_df, test_df, split_metadata = split_by_solar_days(df, day_ids, day_summaries)
    # Keep test_df completely untouched during Phase 3 experimentation.
    del test_df

    train_eng_df = add_engineered_features(train_df)
    val_eng_df = add_engineered_features(val_df)

    # Identical train-only balanced subset and class weights across every ablation arm.
    bal_train_eng_df, class_weights, bal_info = prepare_training_balancing(
        train_eng_df,
        max_per_class=None,
        seed=SEED,
        per_class_caps={0: 60000, 4: 15000},
        class_weight_power=0.5,
    )
    y_train = bal_train_eng_df["f_nv"].to_numpy(dtype=int)
    y_val = val_eng_df["f_nv"].to_numpy(dtype=int)

    shad_idx = CLASS_NAMES.index("Shadowing")
    deg_idx = CLASS_NAMES.index("Degradation")

    arms: list[dict[str, Any]] = [
        {
            "name": "ablation_6_features",
            "feature_cols": list(FEATURES),
            "hidden_layers": (64, 32),
            "controlled_ablation": True,
            "is_full_engineered": False,
        },
        {
            "name": "ablation_8_diff_features",
            "feature_cols": list(DIFF_FEATURES),
            "hidden_layers": (64, 32),
            "controlled_ablation": True,
            "is_full_engineered": False,
        },
        {
            "name": "ablation_11_engineered_64_32",
            "feature_cols": list(ENGINEERED_FEATURES),
            "hidden_layers": (64, 32),
            "controlled_ablation": True,
            "is_full_engineered": True,
        },
        {
            "name": "candidate_11_engineered_32_16",
            "feature_cols": list(ENGINEERED_FEATURES),
            "hidden_layers": (32, 16),
            "controlled_ablation": False,
            "is_full_engineered": True,
        },
    ]

    arm_results: list[dict[str, Any]] = []
    best_eng: dict[str, Any] | None = None

    for arm in arms:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED)

        cols = arm["feature_cols"]
        scaler = StandardScaler()
        scaler.fit(train_eng_df[cols])

        x_train = scaler.transform(bal_train_eng_df[cols])
        x_val = scaler.transform(val_eng_df[cols])

        model = build_ann(
            hidden_layers=arm["hidden_layers"],
            learning_rate=1e-3,
            input_dim=len(cols),
        )
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=6, restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5
            ),
        ]

        t0 = time.time()
        history = model.fit(
            x_train,
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(x_val, y_val),
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=0,
        )
        train_seconds = round(time.time() - t0, 2)

        val_metrics = evaluate_keras_model(model, scaler, val_eng_df, feature_cols=cols)
        cm = val_metrics["confusion_matrix"]["counts"]
        shad_to_deg = int(cm[shad_idx][deg_idx])
        deg_to_shad = int(cm[deg_idx][shad_idx])

        record = {
            "name": arm["name"],
            "controlled_ablation": arm["controlled_ablation"],
            "is_full_engineered": arm["is_full_engineered"],
            "feature_count": len(cols),
            "feature_cols": cols,
            "hidden_layers": list(arm["hidden_layers"]),
            "trainable_params": int(model.count_params()),
            "epochs_ran": len(history.history["loss"]),
            "train_seconds": train_seconds,
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_macro_pr_auc": val_metrics["macro_pr_auc"],
            "val_loss": val_metrics["sparse_categorical_crossentropy_loss"],
            "val_normal_to_shadowing_errors": val_metrics["normal_shadow_errors"][
                "normal_to_shadowing"
            ],
            "val_shadowing_to_degradation_errors": shad_to_deg,
            "val_degradation_to_shadowing_errors": deg_to_shad,
            "validation_metrics": val_metrics,
        }
        arm_results.append(record)
        print(
            f"[{arm['name']}] features={len(cols)} val_acc={record['val_accuracy']:.4f} "
            f"val_macro_f1={record['val_macro_f1']:.4f} "
            f"val_norm->shad={record['val_normal_to_shadowing_errors']} "
            f"val_shad->deg={shad_to_deg} val_deg->shad={deg_to_shad}"
        )

        if arm["is_full_engineered"]:
            score_key = (
                val_metrics["macro_f1"],
                val_metrics["macro_pr_auc"],
                -val_metrics["sparse_categorical_crossentropy_loss"],
            )
            if best_eng is None or score_key > best_eng["score_key"]:
                best_eng = {
                    "record": record,
                    "score_key": score_key,
                    "model": model,
                    "scaler": scaler,
                }

    assert best_eng is not None
    selected_model = best_eng["model"]
    selected_scaler = best_eng["scaler"]
    selected_rec = best_eng["record"]

    model_path = Path(model_out)
    scaler_path = Path(scaler_out)
    selected_model.save(model_path)
    joblib.dump(selected_scaler, scaler_path)

    # Load Phase 2 6-feature validation reference if present (read-only).
    phase2_val_ref = None
    eval_v2_path = BASE_DIR / "evaluation_v2.json"
    if eval_v2_path.exists():
        ev2 = json.loads(eval_v2_path.read_text(encoding="utf-8"))
        phase2_val_ref = {
            "source_file": "evaluation_v2.json",
            "selected_candidate": ev2["validation_model_selection"]["selected_candidate"],
            "validation_metrics": ev2["validation_metrics"],
        }

    baseline_6_arm = next(r for r in arm_results if r["name"] == "ablation_6_features")
    diff_8_arm = next(r for r in arm_results if r["name"] == "ablation_8_diff_features")
    eng_11_arm = next(r for r in arm_results if r["name"] == "ablation_11_engineered_64_32")

    payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "mode": "phase3_feature_engineering_validation_only",
        "test_set_evaluated": False,
        "generalization_note": (
            "Phase 3 compares feature sets strictly on the natural-distribution validation split "
            "(val_days=[6, 9, 14]). The test set (test_days=[7, 10, 15]) was never transformed, "
            "inspected, or evaluated. Validation improvements alone do not establish test-set generalization."
        ),
        "artifacts_saved": {
            "model_path": model_path.name,
            "scaler_path": scaler_path.name,
            "evaluation_path": Path(output_json).name,
            "selected_name": selected_rec["name"],
            "feature_cols": selected_rec["feature_cols"],
            "trainable_params": selected_rec["trainable_params"],
            "phase2_artifacts_preserved": [
                "solar_pv_ann.keras",
                "solar_pv_scaler.pkl",
                "solar_pv_ann_v2.keras",
                "solar_pv_scaler_v2.pkl",
                "samples.csv",
                "results.txt",
                "evaluation.json",
                "evaluation_v2.json",
            ],
        },
        "derived_features_definition": {
            "base_features": FEATURES,
            "derived_features": DERIVED_FEATURES,
            "engineered_features": ENGINEERED_FEATURES,
            "formulas": {
                "v_diff": "vdc1 - vdc2",
                "i_diff": "idc1 - idc2",
                "p1": "idc1 * vdc1",
                "p2": "idc2 * vdc2",
                "p_diff": "p1 - p2",
            },
        },
        "scaler_fit_policy": {
            "fit_on": "train_df_only",
            "fit_rows": len(train_eng_df),
            "features": selected_rec["feature_cols"],
            "mean": [round(float(v), 6) for v in selected_scaler.mean_],
            "scale": [round(float(v), 6) for v in selected_scaler.scale_],
        },
        "training_config": {
            "seed": SEED,
            "epochs_max": epochs,
            "batch_size": batch_size,
            "controlled_architecture": [64, 32],
            "early_stopping": {"monitor": "val_loss", "patience": 6, "restore_best_weights": True},
            "selection_criterion": (
                "highest (val_macro_f1, val_macro_pr_auc, -val_loss) among 11-feature models on val_df only"
            ),
        },
        "split": {
            "strategy": split_metadata["strategy"],
            "train_days": split_metadata["train_days"],
            "val_days": split_metadata["val_days"],
            "test_days_untouched": split_metadata["test_days"],
            "overlapping_rows_across_splits": split_metadata["overlapping_rows_across_splits"],
            "min_cross_split_night_buffer_rows": split_metadata["min_cross_split_night_buffer_rows"],
            "train_natural_rows": split_metadata["distributions"]["train_natural"]["total_rows"],
            "val_natural_rows": split_metadata["distributions"]["val_natural"]["total_rows"],
        },
        "training_balancing_policy": bal_info,
        "ablation_study_validation": [
            {k: v for k, v in r.items() if k != "validation_metrics"} for r in arm_results
        ],
        "shadowing_vs_degradation_validation_comparison": {
            "baseline_6_features": {
                "val_macro_f1": baseline_6_arm["val_macro_f1"],
                "val_normal_to_shadowing_errors": baseline_6_arm["val_normal_to_shadowing_errors"],
                "val_shadowing_to_degradation_errors": baseline_6_arm[
                    "val_shadowing_to_degradation_errors"
                ],
                "val_degradation_to_shadowing_errors": baseline_6_arm[
                    "val_degradation_to_shadowing_errors"
                ],
                "shadowing": baseline_6_arm["validation_metrics"]["per_class"]["Shadowing"],
                "degradation": baseline_6_arm["validation_metrics"]["per_class"]["Degradation"],
            },
            "diff_8_features": {
                "val_macro_f1": diff_8_arm["val_macro_f1"],
                "val_normal_to_shadowing_errors": diff_8_arm["val_normal_to_shadowing_errors"],
                "val_shadowing_to_degradation_errors": diff_8_arm[
                    "val_shadowing_to_degradation_errors"
                ],
                "val_degradation_to_shadowing_errors": diff_8_arm[
                    "val_degradation_to_shadowing_errors"
                ],
                "shadowing": diff_8_arm["validation_metrics"]["per_class"]["Shadowing"],
                "degradation": diff_8_arm["validation_metrics"]["per_class"]["Degradation"],
            },
            "engineered_11_features_controlled": {
                "val_macro_f1": eng_11_arm["val_macro_f1"],
                "val_normal_to_shadowing_errors": eng_11_arm["val_normal_to_shadowing_errors"],
                "val_shadowing_to_degradation_errors": eng_11_arm[
                    "val_shadowing_to_degradation_errors"
                ],
                "val_degradation_to_shadowing_errors": eng_11_arm[
                    "val_degradation_to_shadowing_errors"
                ],
                "shadowing": eng_11_arm["validation_metrics"]["per_class"]["Shadowing"],
                "degradation": eng_11_arm["validation_metrics"]["per_class"]["Degradation"],
            },
        },
        "phase2_baseline_reference_validation": phase2_val_ref,
        "selected_model_validation_metrics": selected_rec["validation_metrics"],
        "arm_validation_metrics": {r["name"]: r["validation_metrics"] for r in arm_results},
    }

    write_evaluation_json(payload, output_json)
    return payload


def run_cv_4fold_v3(
    epochs: int = 40,
    batch_size: int = 256,
    output_json: Path | str = BASE_DIR / "evaluation_v3_cv4fold.json",
) -> dict[str, Any]:
    """Run 4-fold leave-one-fault-day-out CV for V3 strictly on the 13 non-test days."""
    df_raw = load_raw_dataframe(BASE_DIR / "dataset_elec.mat", BASE_DIR / "dataset_amb.mat")
    day_ids, _ = segment_solar_days(df_raw)

    # Strictly exclude held-out test days [7, 10, 15] before any feature work or CV splitting.
    non_test_mask = np.isin(day_ids, NON_TEST_DAYS)
    df_non_test = add_engineered_features(df_raw.loc[non_test_mask].copy())
    non_test_day_ids = day_ids[non_test_mask]
    del df_raw

    splits = build_4fold_splits(
        df_non_test,
        non_test_day_ids,
        folds=CV_4FOLD_VAL_DAYS,
        allowed_days=NON_TEST_DAYS,
    )
    full_fault_days = {11, 12, 13, 14}

    fold_records: list[dict[str, Any]] = []
    fold_24h_metrics: list[dict[str, Any]] = []
    fold_daytime_metrics: list[dict[str, Any]] = []

    for fold_idx, sp in enumerate(splits):
        fold_name = sp["fold_name"]
        train_days = sp["train_days"]
        val_days = sp["val_days"]
        fold_train_df = sp["train_df"]
        fold_val_df = sp["val_df"]
        tr_day_ids = sp["train_day_ids"]

        # Carve an inner early-stopping & selection day strictly from fold_train_df.
        inner_es_day = max(d for d in train_days if d in full_fault_days)
        inner_train_days = tuple(d for d in train_days if d != inner_es_day)
        inner_es_mask = tr_day_ids == inner_es_day
        inner_train_mask = ~inner_es_mask

        inner_train_df = fold_train_df.loc[inner_train_mask]
        inner_es_df = fold_train_df.loc[inner_es_mask]

        # Fit scaler, balancing, and class weights strictly on inner_train_df only.
        scaler = StandardScaler()
        scaler.fit(inner_train_df[ENGINEERED_FEATURES])
        bal_train_df, class_weights, bal_info = prepare_training_balancing(
            inner_train_df,
            max_per_class=None,
            seed=SEED + fold_idx,
            per_class_caps={0: 60000, 4: 15000},
            class_weight_power=0.5,
        )

        x_train = scaler.transform(bal_train_df[ENGINEERED_FEATURES])
        y_train = bal_train_df["f_nv"].to_numpy(dtype=int)
        x_es = scaler.transform(inner_es_df[ENGINEERED_FEATURES])
        y_es = inner_es_df["f_nv"].to_numpy(dtype=int)

        best_inner: dict[str, Any] | None = None
        inner_candidates: list[dict[str, Any]] = []

        for arch_idx, hidden in enumerate(((32, 16), (64, 32))):
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(SEED + fold_idx * 10 + arch_idx)

            model = build_ann(
                hidden_layers=hidden,
                learning_rate=1e-3,
                input_dim=len(ENGINEERED_FEATURES),
            )
            callbacks = [
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=6, restore_best_weights=True
                ),
                tf.keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5
                ),
            ]
            t0 = time.time()
            history = model.fit(
                x_train,
                y_train,
                epochs=epochs,
                batch_size=batch_size,
                validation_data=(x_es, y_es),
                class_weight=class_weights,
                callbacks=callbacks,
                verbose=0,
            )
            train_sec = round(time.time() - t0, 2)
            es_metrics = evaluate_keras_model(
                model, scaler, inner_es_df, feature_cols=ENGINEERED_FEATURES
            )
            cand_rec = {
                "hidden_layers": list(hidden),
                "trainable_params": int(model.count_params()),
                "epochs_ran": len(history.history["loss"]),
                "train_seconds": train_sec,
                "inner_es_macro_f1": es_metrics["macro_f1"],
                "inner_es_macro_pr_auc": es_metrics["macro_pr_auc"],
                "inner_es_loss": es_metrics["sparse_categorical_crossentropy_loss"],
            }
            inner_candidates.append(cand_rec)
            score_key = (
                es_metrics["macro_f1"],
                es_metrics["macro_pr_auc"],
                -es_metrics["sparse_categorical_crossentropy_loss"],
            )
            if best_inner is None or score_key > best_inner["score_key"]:
                best_inner = {
                    "score_key": score_key,
                    "record": cand_rec,
                    "model": model,
                }

        assert best_inner is not None
        fold_model = best_inner["model"]

        # Evaluate selected fold model once on the untouched fold_val_df (24h & daytime).
        x_val_s = scaler.transform(fold_val_df[ENGINEERED_FEATURES])
        y_val = fold_val_df["f_nv"].to_numpy(dtype=int)
        val_probs = fold_model.predict(x_val_s, batch_size=8192, verbose=0)
        val_loss_vec = tf.keras.losses.sparse_categorical_crossentropy(y_val, val_probs).numpy()
        metrics_24h = compute_classification_metrics(
            y_val, val_probs, loss_value=float(np.mean(val_loss_vec))
        )

        dt_mask = fold_val_df["irr"].to_numpy() >= 20.0
        metrics_daytime = compute_classification_metrics(
            y_val[dt_mask],
            val_probs[dt_mask],
            loss_value=float(np.mean(val_loss_vec[dt_mask])),
        )

        print(
            f"[{fold_name}] val_days={list(val_days)} selected={best_inner['record']['hidden_layers']} "
            f"| 24h acc={metrics_24h['accuracy']*100:.2f}% mf1={metrics_24h['macro_f1']:.4f} "
            f"| daytime acc={metrics_daytime['accuracy']*100:.2f}% mf1={metrics_daytime['macro_f1']:.4f} "
            f"N->Shad={metrics_daytime['normal_shadow_errors']['normal_to_shadowing']}"
        )

        fold_24h_metrics.append(metrics_24h)
        fold_daytime_metrics.append(metrics_daytime)
        fold_records.append(
            {
                "fold_name": fold_name,
                "val_days": list(val_days),
                "train_days": list(train_days),
                "inner_train_days": list(inner_train_days),
                "inner_es_day": inner_es_day,
                "scaler_fit_rows": len(inner_train_df),
                "training_balancing_policy": bal_info,
                "inner_selection_candidates": inner_candidates,
                "selected_architecture": best_inner["record"]["hidden_layers"],
                "selected_trainable_params": best_inner["record"]["trainable_params"],
                "val_metrics_24h": metrics_24h,
                "val_metrics_daytime": metrics_daytime,
            }
        )

    agg_24h = aggregate_cv_metrics(fold_24h_metrics)
    agg_daytime = aggregate_cv_metrics(fold_daytime_metrics)

    payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "mode": "phase3_v3_4fold_leave_one_fault_day_out_cv",
        "test_set_evaluated": False,
        "test_days_untouched": list(DEFAULT_TEST_DAYS),
        "non_test_days_evaluated": list(NON_TEST_DAYS),
        "feature_cols": ENGINEERED_FEATURES,
        "isolation_policy": {
            "scaler_fit_on": "fold_inner_train_only",
            "balancing_applied_to": "fold_inner_train_only",
            "early_stopping_and_selection_on": "fold_inner_es_day_within_train_days_only",
            "outer_val_fold_touched_during_training": False,
        },
        "daytime_filter": "irr >= 20.0 W/m2",
        "folds": fold_records,
        "aggregated_24h": agg_24h,
        "aggregated_daytime": agg_daytime,
        "limitations": [
            "String-1 Short-Circuit (0/4,817 rows) and steady-state String-1 Degradation (0 steady episodes) do not exist in the 13 non-test days.",
            "All Short-Circuit, Degradation, and Open-Circuit samples occur strictly at irr > 800 W/m2 (0 samples below 800 W/m2).",
            "Open-Circuit polarity is asymmetric across held-out folds: Fold 2 (Day 12) tests String-2 only (0/1,206) while Fold 4 (Day 14) tests 99% String-1 (1,194/12).",
            "All 13 non-test days come from a single 5 kW PV plant over one 16-day campaign; cross-site and seasonal generalization are not tested.",
            "Held-out test days [7, 10, 15] were kept completely untouched (test_set_evaluated=false).",
        ],
    }

    write_evaluation_json(payload, output_json)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Leakage-aware Solar PV training & evaluation")
    parser.add_argument(
        "--mode",
        choices=("evaluate-existing", "train", "train-engineered", "cv-4fold-v3"),
        default="evaluate-existing",
        help="Evaluation/training mode (use cv-4fold-v3 for 4-fold leave-one-fault-day-out CV).",
    )
    parser.add_argument(
        "--max-train-per-class",
        type=int,
        default=15000,
        help="Only for evaluate-existing: cap per-class samples in training policy summary.",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=None,
        help="Output path for newly trained Keras model.",
    )
    parser.add_argument(
        "--scaler-out",
        type=Path,
        default=None,
        help="Output path for newly fitted StandardScaler.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (defaults to evaluation.json, evaluation_v2.json, or evaluation_v3_engineered.json).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "evaluate-existing":
        out_json = args.output or (BASE_DIR / "evaluation.json")
        cap = None if args.max_train_per_class <= 0 else args.max_train_per_class
        payload = run_evaluate_existing(max_train_per_class=cap, output_json=out_json)
        tm = payload["test_metrics"]
        print(f"\nEvaluation saved to {out_json}")
        print(f"Day-Block Test Samples:   {tm['samples']:,}")
        print(f"Accuracy:                 {tm['accuracy'] * 100:.2f}%")
        print(f"Macro F1:                 {tm['macro_f1']:.4f}")
        print(f"Macro PR-AUC:             {tm['macro_pr_auc']:.4f}")
        print(f"Normal -> Shadowing FA:   {tm['normal_shadow_errors']['normal_to_shadowing']:,}")
    elif args.mode == "train":
        out_json = args.output or (BASE_DIR / "evaluation_v2.json")
        model_out = args.model_out or (BASE_DIR / "solar_pv_ann_v2.keras")
        scaler_out = args.scaler_out or (BASE_DIR / "solar_pv_scaler_v2.pkl")
        payload = run_train(
            model_out=model_out,
            scaler_out=scaler_out,
            output_json=out_json,
        )
        tm = payload["test_metrics"]
        print(f"\nEvaluation saved to {out_json}")
        print(f"Day-Block Test Samples:   {tm['samples']:,}")
        print(f"Accuracy:                 {tm['accuracy'] * 100:.2f}%")
        print(f"Macro F1:                 {tm['macro_f1']:.4f}")
        print(f"Macro PR-AUC:             {tm['macro_pr_auc']:.4f}")
        print(f"Normal -> Shadowing FA:   {tm['normal_shadow_errors']['normal_to_shadowing']:,}")
    elif args.mode == "train-engineered":
        out_json = args.output or (BASE_DIR / "evaluation_v3_engineered.json")
        model_out = args.model_out or (BASE_DIR / "solar_pv_ann_v3_engineered.keras")
        scaler_out = args.scaler_out or (BASE_DIR / "solar_pv_scaler_v3_engineered.pkl")
        payload = run_train_engineered(
            model_out=model_out,
            scaler_out=scaler_out,
            output_json=out_json,
        )
        vm = payload["selected_model_validation_metrics"]
        print(f"\nPhase 3 validation evaluation saved to {out_json} (test_df untouched)")
        print(f"Selected Model:           {payload['artifacts_saved']['selected_name']}")
        print(f"Validation Samples:       {vm['samples']:,}")
        print(f"Val Accuracy:             {vm['accuracy'] * 100:.2f}%")
        print(f"Val Macro F1:             {vm['macro_f1']:.4f}")
        print(f"Val Macro PR-AUC:         {vm['macro_pr_auc']:.4f}")
        print(f"Val Normal -> Shadow FA:  {vm['normal_shadow_errors']['normal_to_shadowing']:,}")
    else:
        out_json = args.output or (BASE_DIR / "evaluation_v3_cv4fold.json")
        payload = run_cv_4fold_v3(output_json=out_json)
        p24 = payload["aggregated_24h"]["pooled_oof"]
        pdt = payload["aggregated_daytime"]["pooled_oof"]
        adt = payload["aggregated_daytime"]["across_folds"]
        print(f"\n4-fold CV evaluation saved to {out_json} (test days untouched)")
        print(f"Pooled 24h  (n={p24['samples']:,}): acc={p24['accuracy']*100:.2f}%, macro_f1={p24['macro_f1']:.4f}")
        print(
            f"Pooled Day  (n={pdt['samples']:,}): acc={pdt['accuracy']*100:.2f}%, "
            f"macro_f1={pdt['macro_f1']:.4f} (mean={adt['macro_f1_mean']:.4f} +/- {adt['macro_f1_std']:.4f})"
        )


if __name__ == "__main__":
    main()
