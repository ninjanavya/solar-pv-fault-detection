"""Unit and contract tests for leakage-aware solar-day splitting and evaluation.json."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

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
    prepare_training_balancing,
    segment_solar_days,
    split_by_solar_days,
)

BASE_DIR = Path(__file__).resolve().parent.parent


def _make_synthetic_multiday_df(num_days: int = 4, day_len: int = 200) -> pd.DataFrame:
    """Build a synthetic multi-day sequential PV dataset separated by dark stretches."""
    rng = np.random.default_rng(123)
    frames = []
    for d in range(num_days):
        t = np.linspace(0, np.pi, day_len)
        # First 40 and last 40 rows of each day are dark (irr < 5.0)
        irr = np.maximum(0.0, 900.0 * np.sin(t))
        irr[:40] = 0.5
        irr[-40:] = 0.5
        labels = np.zeros(day_len, dtype=int)
        # Place all 5 classes strictly in daytime middle of every day
        labels[50:65] = 1
        labels[65:80] = 2
        labels[80:95] = 3
        labels[95:125] = 4

        day_df = pd.DataFrame(
            {
                "irr": irr,
                "pvt": 25.0 + 15.0 * np.sin(t) + rng.normal(0, 0.1, day_len),
                "idc1": 8.0 * (irr / 900.0) + rng.normal(0, 0.05, day_len),
                "idc2": 8.0 * (irr / 900.0) + rng.normal(0, 0.05, day_len),
                "vdc1": 280.0 + rng.normal(0, 1.0, day_len),
                "vdc2": 280.0 + rng.normal(0, 1.0, day_len),
                "f_nv": labels,
            }
        )
        frames.append(day_df)
    return pd.concat(frames, ignore_index=True)


class TestSolarDaySplitting(unittest.TestCase):
    def test_day_segmentation_and_zero_leakage_split(self) -> None:
        df = _make_synthetic_multiday_df(num_days=4, day_len=200)
        day_ids, summaries = segment_solar_days(df, irr_threshold=5.0, min_dark_len=20)
        self.assertEqual(len(summaries), 4)

        train_df, val_df, test_df, meta = split_by_solar_days(
            df,
            day_ids,
            summaries,
            train_days=(0, 1),
            val_days=(2,),
            test_days=(3,),
        )
        self.assertEqual(meta["overlapping_rows_across_splits"], 0)
        self.assertGreaterEqual(meta["min_cross_split_night_buffer_rows"], 40)

        # Disjoint indices covering full dataset
        self.assertEqual(len(train_df) + len(val_df) + len(test_df), len(df))
        self.assertTrue(set(train_df.index).isdisjoint(val_df.index))
        self.assertTrue(set(train_df.index).isdisjoint(test_df.index))
        self.assertTrue(set(val_df.index).isdisjoint(test_df.index))

        # Validation and test retain exact natural class counts of their assigned days
        self.assertEqual(
            meta["distributions"]["val_natural"]["counts"],
            summaries[2]["class_counts"],
        )
        self.assertEqual(
            meta["distributions"]["test_natural"]["counts"],
            summaries[3]["class_counts"],
        )

    def test_training_only_balancing_does_not_touch_val_or_test(self) -> None:
        df = _make_synthetic_multiday_df(num_days=4, day_len=200)
        day_ids, summaries = segment_solar_days(df, irr_threshold=5.0, min_dark_len=20)
        train_df, val_df, test_df, _ = split_by_solar_days(
            df,
            day_ids,
            summaries,
            train_days=(0, 1),
            val_days=(2,),
            test_days=(3,),
        )
        val_counts_before = val_df["f_nv"].value_counts().to_dict()
        test_counts_before = test_df["f_nv"].value_counts().to_dict()

        bal_train, weights, info = prepare_training_balancing(train_df, max_per_class=40, seed=42)
        self.assertEqual(info["applied_to"], "train_only")
        self.assertEqual(info["duplicate_rows_after"], 0)
        self.assertLessEqual(max(info["after_counts"].values()), 40)
        self.assertEqual(set(weights.keys()), set(range(len(CLASS_NAMES))))
        self.assertEqual(len(bal_train[FEATURES].columns), len(FEATURES))

        # Val and test are untouched
        self.assertEqual(val_df["f_nv"].value_counts().to_dict(), val_counts_before)
        self.assertEqual(test_df["f_nv"].value_counts().to_dict(), test_counts_before)

    def test_training_only_per_class_caps_and_damped_weights(self) -> None:
        df = _make_synthetic_multiday_df(num_days=4, day_len=200)
        day_ids, summaries = segment_solar_days(df, irr_threshold=5.0, min_dark_len=20)
        train_df, _, _, _ = split_by_solar_days(
            df,
            day_ids,
            summaries,
            train_days=(0, 1),
            val_days=(2,),
            test_days=(3,),
        )
        _, weights, info = prepare_training_balancing(
            train_df,
            max_per_class=None,
            seed=42,
            per_class_caps={0: 80, 4: 35},
            class_weight_power=0.5,
        )
        self.assertEqual(info["after_counts"]["Normal"], 80)
        self.assertEqual(info["after_counts"]["Shadowing"], 35)
        self.assertEqual(info["class_weight_power"], 0.5)
        self.assertAlmostEqual(float(np.mean(list(weights.values()))), 1.0, places=5)

    def test_compute_classification_metrics_includes_pr_auc(self) -> None:
        y_true = np.array([0, 0, 1, 2, 3, 4])
        probs = np.array(
            [
                [0.9, 0.025, 0.025, 0.025, 0.025],
                [0.8, 0.05, 0.05, 0.05, 0.05],
                [0.05, 0.85, 0.05, 0.025, 0.025],
                [0.05, 0.05, 0.85, 0.025, 0.025],
                [0.05, 0.025, 0.025, 0.85, 0.05],
                [0.05, 0.025, 0.025, 0.05, 0.85],
            ]
        )
        metrics = compute_classification_metrics(y_true, probs, loss_value=0.15)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["macro_f1"], 1.0)
        self.assertEqual(metrics["macro_pr_auc"], 1.0)
        self.assertEqual(len(metrics["confusion_matrix"]["counts"]), len(CLASS_NAMES))
        for cls in CLASS_NAMES:
            self.assertIn("pr_auc", metrics["per_class"][cls])


class TestEvaluationJsonArtifact(unittest.TestCase):
    def test_evaluation_json_schema_and_invariants(self) -> None:
        eval_path = BASE_DIR / "evaluation.json"
        self.assertTrue(eval_path.exists(), "evaluation.json must exist after Phase 1 evaluation")
        data = json.loads(eval_path.read_text(encoding="utf-8"))

        self.assertEqual(data["mode"], "evaluate_existing_ann")
        self.assertFalse(data["artifacts_evaluated"]["artifacts_modified"])
        self.assertEqual(data["split"]["overlapping_rows_across_splits"], 0)
        self.assertGreater(data["split"]["min_cross_split_night_buffer_rows"], 10000)
        self.assertEqual(data["training_balancing_policy"]["applied_to"], "train_only")

        for key in ("validation_metrics", "test_metrics", "test_metrics_excluding_legacy_train_rows"):
            m = data[key]
            self.assertIn("accuracy", m)
            self.assertIn("macro_f1", m)
            self.assertIn("macro_pr_auc", m)
            self.assertEqual(len(m["confusion_matrix"]["counts"]), len(CLASS_NAMES))
            for cls in CLASS_NAMES:
                self.assertIn("precision", m["per_class"][cls])
                self.assertIn("recall", m["per_class"][cls])
                self.assertIn("f1", m["per_class"][cls])
                self.assertIn("pr_auc", m["per_class"][cls])

    def test_evaluation_v2_json_and_artifacts(self) -> None:
        eval_v2_path = BASE_DIR / "evaluation_v2.json"
        self.assertTrue(eval_v2_path.exists(), "evaluation_v2.json must exist after Phase 2 training")
        data = json.loads(eval_v2_path.read_text(encoding="utf-8"))

        self.assertEqual(data["mode"], "train_new_ann_from_scratch")
        self.assertEqual(data["scaler_fit_policy"]["fit_on"], "train_df_only")
        self.assertEqual(data["training_config"]["test_set_evaluations_performed"], 1)
        self.assertEqual(data["training_balancing_policy"]["applied_to"], "train_only")
        self.assertEqual(data["split"]["overlapping_rows_across_splits"], 0)
        self.assertEqual(data["split"]["train_days"], [0, 1, 2, 3, 4, 5, 8, 11, 12, 13])
        self.assertEqual(data["split"]["val_days"], [6, 9, 14])
        self.assertEqual(data["split"]["test_days"], [7, 10, 15])

        model_path = BASE_DIR / data["artifacts_saved"]["model_path"]
        scaler_path = BASE_DIR / data["artifacts_saved"]["scaler_path"]
        self.assertTrue(model_path.exists())
        self.assertTrue(scaler_path.exists())

        for key in ("validation_metrics", "test_metrics"):
            m = data[key]
            self.assertIn("normal_shadow_errors", m)
            self.assertIn("macro_f1", m)
            self.assertIn("macro_pr_auc", m)
            self.assertEqual(len(m["confusion_matrix"]["counts"]), len(CLASS_NAMES))
            for cls in CLASS_NAMES:
                self.assertIn("pr_auc", m["per_class"][cls])

    def test_evaluation_v3_engineered_json_and_artifacts(self) -> None:
        eval_v3_path = BASE_DIR / "evaluation_v3_engineered.json"
        self.assertTrue(
            eval_v3_path.exists(),
            "evaluation_v3_engineered.json must exist after Phase 3 experiment",
        )
        data = json.loads(eval_v3_path.read_text(encoding="utf-8"))

        self.assertEqual(data["mode"], "phase3_feature_engineering_validation_only")
        self.assertFalse(data["test_set_evaluated"])
        self.assertNotIn("test_metrics", data)
        self.assertEqual(data["scaler_fit_policy"]["fit_on"], "train_df_only")
        self.assertEqual(data["training_balancing_policy"]["applied_to"], "train_only")
        self.assertEqual(data["split"]["overlapping_rows_across_splits"], 0)
        self.assertEqual(
            data["derived_features_definition"]["engineered_features"],
            ENGINEERED_FEATURES,
        )

        # Verify all 3 controlled ablation arms exist
        arm_names = [a["name"] for a in data["ablation_study_validation"]]
        self.assertIn("ablation_6_features", arm_names)
        self.assertIn("ablation_8_diff_features", arm_names)
        self.assertIn("ablation_11_engineered_64_32", arm_names)

        model_path = BASE_DIR / data["artifacts_saved"]["model_path"]
        scaler_path = BASE_DIR / data["artifacts_saved"]["scaler_path"]
        self.assertTrue(model_path.exists())
        self.assertTrue(scaler_path.exists())


class TestFeatureEngineeringAndLeakage(unittest.TestCase):
    def test_derived_feature_calculations_and_column_order(self) -> None:
        raw = pd.DataFrame(
            {
                "vdc2": [280.0, 240.0],
                "irr": [850.0, 920.0],
                "idc2": [6.0, 8.0],
                "pvt": [45.0, 48.0],
                "vdc1": [255.0, 260.0],
                "idc1": [8.0, 9.0],
                "f_nv": [4, 2],
            }
        )
        eng = add_engineered_features(raw)

        # Exact deterministic column order: 11 engineered features first, then f_nv
        self.assertEqual(list(eng.columns), ENGINEERED_FEATURES + ["f_nv"])
        self.assertEqual(len(DERIVED_FEATURES), 5)
        self.assertEqual(len(DIFF_FEATURES), 8)
        self.assertEqual(len(ENGINEERED_FEATURES), 11)

        # Row 0: v_diff = 255 - 280 = -25, i_diff = 8 - 6 = 2, p1 = 2040, p2 = 1680, p_diff = 360
        self.assertAlmostEqual(float(eng.loc[0, "v_diff"]), -25.0)
        self.assertAlmostEqual(float(eng.loc[0, "i_diff"]), 2.0)
        self.assertAlmostEqual(float(eng.loc[0, "p1"]), 2040.0)
        self.assertAlmostEqual(float(eng.loc[0, "p2"]), 1680.0)
        self.assertAlmostEqual(float(eng.loc[0, "p_diff"]), 360.0)

        # Row 1: v_diff = 260 - 240 = 20, i_diff = 9 - 8 = 1, p1 = 2340, p2 = 1920, p_diff = 420
        self.assertAlmostEqual(float(eng.loc[1, "v_diff"]), 20.0)
        self.assertAlmostEqual(float(eng.loc[1, "i_diff"]), 1.0)
        self.assertAlmostEqual(float(eng.loc[1, "p1"]), 2340.0)
        self.assertAlmostEqual(float(eng.loc[1, "p2"]), 1920.0)
        self.assertAlmostEqual(float(eng.loc[1, "p_diff"]), 420.0)

    def test_rejects_missing_columns_and_non_finite_values(self) -> None:
        valid = _make_synthetic_multiday_df(num_days=1, day_len=150).iloc[:5].copy()
        with self.assertRaises(ValueError):
            add_engineered_features(valid.drop(columns=["vdc2"]))

        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                corrupted = valid.copy()
                corrupted.loc[corrupted.index[0], "irr"] = bad
                with self.assertRaises(ValueError):
                    add_engineered_features(corrupted)

    def test_row_wise_independence_and_scaler_isolation(self) -> None:
        from sklearn.preprocessing import StandardScaler

        df = _make_synthetic_multiday_df(num_days=4, day_len=200)
        day_ids, summaries = segment_solar_days(df, irr_threshold=5.0, min_dark_len=20)
        train_df, val_df, test_df, _ = split_by_solar_days(
            df,
            day_ids,
            summaries,
            train_days=(0, 1),
            val_days=(2,),
            test_days=(3,),
        )

        # Adding derived features per split equals computing row-wise on single rows (no cross-row leakage)
        val_eng_split = add_engineered_features(val_df)
        val_eng_single = add_engineered_features(val_df.iloc[[50]])
        np.testing.assert_allclose(
            val_eng_split.iloc[50][ENGINEERED_FEATURES].to_numpy(dtype=float),
            val_eng_single.iloc[0][ENGINEERED_FEATURES].to_numpy(dtype=float),
        )

        # Scaler fitted on train_eng only is unaffected by extreme shifts in val/test
        train_eng = add_engineered_features(train_df)
        scaler = StandardScaler().fit(train_eng[ENGINEERED_FEATURES])
        self.assertEqual(int(scaler.n_samples_seen_), len(train_df))
        np.testing.assert_allclose(
            scaler.mean_, train_eng[ENGINEERED_FEATURES].mean().to_numpy()
        )
        # Ensure test_df remains unmodified
        self.assertEqual(list(test_df.columns), FEATURES + ["f_nv"])


class TestFourFoldCrossValidation(unittest.TestCase):
    def test_cv_day_constants_exclude_held_out_test_days(self) -> None:
        self.assertEqual(DEFAULT_TEST_DAYS, (7, 10, 15))
        self.assertTrue(set(NON_TEST_DAYS).isdisjoint(DEFAULT_TEST_DAYS))
        self.assertEqual(len(NON_TEST_DAYS), 13)

        val_union: list[int] = []
        for val_days in CV_4FOLD_VAL_DAYS.values():
            val_union.extend(val_days)
        self.assertEqual(len(val_union), len(set(val_union)))
        self.assertEqual(set(val_union), set(NON_TEST_DAYS))
        self.assertTrue(set(val_union).isdisjoint(DEFAULT_TEST_DAYS))

    def test_build_4fold_splits_enforces_isolation_and_class_coverage(self) -> None:
        df = _make_synthetic_multiday_df(num_days=16, day_len=200)
        day_ids, _ = segment_solar_days(df, irr_threshold=5.0, min_dark_len=20)
        with self.assertRaises(ValueError):
            build_4fold_splits(df, day_ids)

        non_test_mask = ~np.isin(day_ids, DEFAULT_TEST_DAYS)
        non_test_df = df.loc[non_test_mask]
        non_test_day_ids = day_ids[non_test_mask]
        folds = build_4fold_splits(non_test_df, non_test_day_ids)
        self.assertEqual(len(folds), 4)

        seen_val_indices: set[int] = set()
        for fold in folds:
            train_days = set(fold["train_days"])
            val_days = set(fold["val_days"])
            self.assertTrue(train_days.isdisjoint(val_days))
            self.assertTrue(train_days.isdisjoint(DEFAULT_TEST_DAYS))
            self.assertTrue(val_days.isdisjoint(DEFAULT_TEST_DAYS))
            self.assertEqual(train_days | val_days, set(NON_TEST_DAYS))

            train_idx = set(fold["train_df"].index.tolist())
            val_idx = set(fold["val_df"].index.tolist())
            self.assertTrue(train_idx.isdisjoint(val_idx))
            self.assertTrue(seen_val_indices.isdisjoint(val_idx))
            seen_val_indices.update(val_idx)

            expected_classes = set(range(len(CLASS_NAMES)))
            self.assertEqual(set(fold["train_df"]["f_nv"].unique()), expected_classes)
            self.assertEqual(set(fold["val_df"]["f_nv"].unique()), expected_classes)

        with self.assertRaises(ValueError):
            build_4fold_splits(df, day_ids, folds={"bad_fold": (7,)})

    def test_aggregate_cv_metrics_pools_confusion_and_averages_folds(self) -> None:
        probs_perfect = np.eye(len(CLASS_NAMES), dtype=float)
        y_true = np.arange(len(CLASS_NAMES), dtype=int)
        m1 = compute_classification_metrics(y_true, probs_perfect, loss_value=0.1)

        probs_one_err = probs_perfect.copy()
        probs_one_err[0] = np.array([0.1, 0.0, 0.0, 0.0, 0.9])
        m2 = compute_classification_metrics(y_true, probs_one_err, loss_value=0.3)

        agg = aggregate_cv_metrics([m1, m2])
        self.assertEqual(agg["num_folds"], 2)
        pooled = agg["pooled_oof"]
        self.assertEqual(pooled["samples"], 10)
        self.assertEqual(pooled["correct"], 9)
        self.assertEqual(pooled["total_errors"], 1)
        self.assertAlmostEqual(pooled["accuracy"], 0.9, places=6)
        self.assertEqual(pooled["normal_shadow_errors"]["normal_to_shadowing"], 1)

        across = agg["across_folds"]
        self.assertAlmostEqual(across["accuracy_mean"], 0.9, places=6)
        self.assertAlmostEqual(across["accuracy_min"], 0.8, places=6)
        self.assertAlmostEqual(across["accuracy_max"], 1.0, places=6)

    def test_evaluation_v3_cv4fold_json_contract(self) -> None:
        cv_path = BASE_DIR / "evaluation_v3_cv4fold.json"
        self.assertTrue(cv_path.exists(), "evaluation_v3_cv4fold.json must exist")
        data = json.loads(cv_path.read_text(encoding="utf-8"))

        self.assertEqual(data["mode"], "phase3_v3_4fold_leave_one_fault_day_out_cv")
        self.assertFalse(data["test_set_evaluated"])
        self.assertEqual(data["test_days_untouched"], [7, 10, 15])
        self.assertEqual(data["non_test_days_evaluated"], list(NON_TEST_DAYS))
        self.assertEqual(data["feature_cols"], ENGINEERED_FEATURES)
        self.assertFalse(data["isolation_policy"]["outer_val_fold_touched_during_training"])
        self.assertEqual(data["isolation_policy"]["scaler_fit_on"], "fold_inner_train_only")
        self.assertEqual(data["isolation_policy"]["balancing_applied_to"], "fold_inner_train_only")

        folds = data["folds"]
        self.assertEqual(len(folds), 4)
        for idx, fold in enumerate(folds, start=1):
            expected_name = f"fold_{idx}"
            self.assertEqual(fold["fold_name"], expected_name)
            self.assertEqual(fold["val_days"], list(CV_4FOLD_VAL_DAYS[expected_name]))
            self.assertTrue(set(fold["train_days"]).isdisjoint(fold["val_days"]))
            self.assertTrue(set(fold["train_days"]).isdisjoint([7, 10, 15]))
            self.assertTrue(set(fold["val_days"]).isdisjoint([7, 10, 15]))
            self.assertIn(fold["inner_es_day"], fold["train_days"])
            self.assertNotIn(fold["inner_es_day"], fold["inner_train_days"])
            self.assertEqual(fold["training_balancing_policy"]["applied_to"], "train_only")

        agg_24h = data["aggregated_24h"]
        agg_day = data["aggregated_daytime"]
        cm_24h = agg_24h["pooled_oof"]["confusion_matrix"]["counts"]
        cm_day = agg_day["pooled_oof"]["confusion_matrix"]["counts"]
        self.assertEqual(sum(sum(r) for r in cm_24h), agg_24h["pooled_oof"]["samples"])
        self.assertEqual(sum(sum(r) for r in cm_day), agg_day["pooled_oof"]["samples"])
        self.assertEqual(agg_24h["pooled_oof"]["samples"], 1116567)
        self.assertEqual(agg_day["pooled_oof"]["samples"], 493827)
        self.assertTrue(len(data["limitations"]) >= 4)


if __name__ == "__main__":
    unittest.main()
