"""Unit and contract tests for Solar PV fault inference, validation, and metrics parsing."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from pv_evaluation import ENGINEERED_FEATURES
from pv_fault import (
    BASE_DIR,
    CLASS_NAMES,
    DEFAULT_VALUES,
    FEATURES,
    load_assets,
    load_evaluation_summary,
    load_json_evaluation,
    load_v3_assets,
    predict_batch,
    predict_fault,
    validate_sensor_inputs,
)


class TestValidation(unittest.TestCase):
    def test_valid_default_inputs_produce_no_warnings(self) -> None:
        warnings = validate_sensor_inputs(DEFAULT_VALUES)
        self.assertEqual(warnings, [])

    def test_out_of_typical_range_returns_warning(self) -> None:
        # 1600 W/m² is within hard bounds [-5, 2000] but above typical [0, 1500]
        vals = {**DEFAULT_VALUES, "irr": 1600.0}
        warnings = validate_sensor_inputs(vals)
        self.assertEqual(len(warnings), 1)
        self.assertIn("irr", warnings[0])

    def test_rejects_nan_and_inf(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_sensor_inputs({**DEFAULT_VALUES, "irr": bad})

    def test_rejects_physical_out_of_bounds(self) -> None:
        with self.assertRaises(ValueError):
            validate_sensor_inputs({**DEFAULT_VALUES, "irr": -50.0})
        with self.assertRaises(ValueError):
            validate_sensor_inputs({**DEFAULT_VALUES, "vdc1": 2500.0})

    def test_rejects_missing_or_wrong_length(self) -> None:
        with self.assertRaises(ValueError):
            validate_sensor_inputs({"irr": 500.0})
        with self.assertRaises(ValueError):
            validate_sensor_inputs([1.0, 2.0, 3.0])


class TestModelAndScalerContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model, cls.scaler = load_assets(BASE_DIR)

    def test_scaler_and_model_shapes(self) -> None:
        self.assertEqual(self.scaler.n_features_in_, len(FEATURES))
        self.assertEqual(list(self.scaler.feature_names_in_), FEATURES)
        self.assertEqual(self.model.input_shape, (None, len(FEATURES)))
        self.assertEqual(self.model.output_shape, (None, len(CLASS_NAMES)))
        self.assertEqual(self.model.count_params(), 837)

    def test_single_prediction_contract_and_determinism(self) -> None:
        res1 = predict_fault(self.model, self.scaler, DEFAULT_VALUES)
        res2 = predict_fault(self.model, self.scaler, [DEFAULT_VALUES[f] for f in FEATURES])

        self.assertIn(res1.predicted_class, CLASS_NAMES)
        self.assertEqual(res1.predicted_class, "Short-Circuit")
        self.assertTrue(math.isclose(float(res1.probabilities.sum()), 1.0, rel_tol=1e-5, abs_tol=1e-5))
        np.testing.assert_allclose(res1.probabilities, res2.probabilities, rtol=1e-6, atol=1e-6)

    def test_samples_csv_predictions(self) -> None:
        samples_path = Path(BASE_DIR) / "samples.csv"
        self.assertTrue(samples_path.exists(), "samples.csv must exist in repository root")
        df = pd.read_csv(samples_path)
        self.assertTrue(set(FEATURES + ["f_nv"]).issubset(df.columns))

        for _, row in df.iterrows():
            vals = {f: float(row[f]) for f in FEATURES}
            res = predict_fault(self.model, self.scaler, vals)
            expected = CLASS_NAMES[int(row["f_nv"])]
            self.assertEqual(res.predicted_class, expected)

    def test_batch_prediction_valid_and_invalid_cases(self) -> None:
        df = pd.read_csv(BASE_DIR / "samples.csv")
        out, warnings = predict_batch(self.model, self.scaler, df)
        self.assertEqual(warnings, [])
        self.assertEqual(len(out), len(df))
        self.assertTrue(out["match"].all())

        # Out-of-typical-range warning without failing
        outlier_df = df.iloc[[0]][FEATURES].copy()
        outlier_df["irr"] = 1600.0
        _, out_warnings = predict_batch(self.model, self.scaler, outlier_df)
        self.assertEqual(len(out_warnings), 1)

        # Empty DataFrame rejected
        with self.assertRaises(ValueError):
            predict_batch(self.model, self.scaler, df.iloc[0:0])

        # Missing column rejected
        with self.assertRaises(ValueError):
            predict_batch(self.model, self.scaler, df[["irr", "pvt"]])

        # Non-finite / NaN value rejected
        bad_nan = df.iloc[[0]][FEATURES].copy()
        bad_nan["irr"] = float("nan")
        with self.assertRaises(ValueError):
            predict_batch(self.model, self.scaler, bad_nan)

        # Out-of-physical-bounds rejected
        bad_bounds = df.iloc[[0]][FEATURES].copy()
        bad_bounds["vdc1"] = 2000.0
        with self.assertRaises(ValueError):
            predict_batch(self.model, self.scaler, bad_bounds)


class TestEvaluationSync(unittest.TestCase):
    def test_results_txt_parses_consistently(self) -> None:
        summary = load_evaluation_summary(BASE_DIR / "results.txt")
        self.assertAlmostEqual(summary["test_accuracy"], 0.9844, places=4)
        self.assertEqual(summary["total_samples"], 5000)
        self.assertEqual(summary["correct_samples"], 4922)
        self.assertEqual(summary["total_errors"], 78)
        self.assertEqual(summary["normal_shadow_errors"], 67)
        self.assertEqual(summary["confusion_matrix"].shape, (5, 5))
        self.assertEqual(len(summary["comparison"]), 6)
        self.assertEqual(len(summary["net_sizes"]), 4)
        self.assertEqual(len(summary["feature_importance"]), 6)
        self.assertAlmostEqual(summary["final_val_acc"], 0.986, places=3)

    def test_readme_matches_evaluation_artifacts(self) -> None:
        readme = (BASE_DIR / "README.md").read_text(encoding="utf-8")

        # Legacy V1 results.txt reference remains accurately cited
        summary = load_evaluation_summary(BASE_DIR / "results.txt")
        self.assertIn(f"{summary['test_accuracy'] * 100:.2f}%", readme)
        self.assertIn(f"{summary['correct_samples']:,} / {summary['total_samples']:,}", readme)
        self.assertIn(f"{summary['normal_shadow_errors']} of {summary['total_errors']}", readme)

        # Phase 1-3 structured JSON metrics remain synchronized with README.md
        ev1 = load_json_evaluation(BASE_DIR / "evaluation.json")
        ev2 = load_json_evaluation(BASE_DIR / "evaluation_v2.json")
        ev3 = load_json_evaluation(BASE_DIR / "evaluation_v3_engineered.json")

        self.assertIn(f"{ev1['test_metrics']['accuracy'] * 100:.2f}%", readme)
        self.assertIn(f"{ev1['test_metrics']['macro_f1']:.4f}", readme)
        self.assertIn(f"{ev2['test_metrics']['accuracy'] * 100:.2f}%", readme)
        self.assertIn(f"{ev2['test_metrics']['macro_f1']:.4f}", readme)
        self.assertIn(
            f"{ev2['test_metrics']['normal_shadow_errors']['normal_to_shadowing']:,}",
            readme,
        )

        v3_val = ev3["selected_model_validation_metrics"]
        self.assertFalse(ev3["test_set_evaluated"])
        self.assertIn(f"{v3_val['accuracy'] * 100:.2f}%", readme)
        self.assertIn(f"{v3_val['macro_f1']:.4f}", readme)
        self.assertIn(f"{v3_val['macro_pr_auc']:.4f}", readme)
        self.assertIn(f"{v3_val['normal_shadow_errors']['normal_to_shadowing']:,}", readme)
        self.assertIn("test_set_evaluated: false", readme)


class TestV3EngineeredContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model, cls.scaler = load_v3_assets(BASE_DIR)

    def test_v3_scaler_and_model_shapes(self) -> None:
        self.assertEqual(self.scaler.n_features_in_, len(ENGINEERED_FEATURES))
        self.assertEqual(list(self.scaler.feature_names_in_), ENGINEERED_FEATURES)
        self.assertEqual(self.model.input_shape, (None, len(ENGINEERED_FEATURES)))
        self.assertEqual(self.model.output_shape, (None, len(CLASS_NAMES)))
        self.assertEqual(self.model.count_params(), 997)

    def test_v3_single_and_batch_predictions(self) -> None:
        res1 = predict_fault(self.model, self.scaler, DEFAULT_VALUES)
        res2 = predict_fault(self.model, self.scaler, [DEFAULT_VALUES[f] for f in FEATURES])
        self.assertEqual(res1.predicted_class, "Short-Circuit")
        self.assertTrue(math.isclose(float(res1.probabilities.sum()), 1.0, rel_tol=1e-5, abs_tol=1e-5))
        np.testing.assert_allclose(res1.probabilities, res2.probabilities, rtol=1e-6, atol=1e-6)

        df = pd.read_csv(BASE_DIR / "samples.csv")
        out, warnings = predict_batch(self.model, self.scaler, df)
        self.assertEqual(warnings, [])
        self.assertEqual(len(out), len(df))
        self.assertTrue(out["match"].all())

    def test_load_v3_json_evaluation(self) -> None:
        ev3 = load_json_evaluation(BASE_DIR / "evaluation_v3_engineered.json")
        self.assertFalse(ev3["test_set_evaluated"])
        self.assertEqual(ev3["artifacts_saved"]["feature_cols"], ENGINEERED_FEATURES)

    def test_predict_cli_supports_v1_v2_v3(self) -> None:
        from predict import load_model_for_version

        expected_dims = {"v1": (6, 837), "v2": (6, 2693), "v3": (11, 997)}
        for ver, (n_feat, params) in expected_dims.items():
            with self.subTest(version=ver):
                m, s = load_model_for_version(ver, BASE_DIR)
                self.assertEqual(s.n_features_in_, n_feat)
                self.assertEqual(m.count_params(), params)
                res = predict_fault(m, s, DEFAULT_VALUES)
                self.assertEqual(res.predicted_class, "Short-Circuit")


if __name__ == "__main__":
    unittest.main()
