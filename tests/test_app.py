"""Streamlit AppTest smoke and UI-state tests for app.py."""

from __future__ import annotations

import os
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from pv_fault import BASE_DIR


class TestStreamlitApp(unittest.TestCase):
    def test_startup_and_tabs(self) -> None:
        at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=60)
        at.run()
        self.assertFalse(at.exception, f"App startup raised exception: {at.exception}")
        self.assertEqual(len(at.tabs), 4)
        self.assertEqual(len(at.number_input), 6)

        # Verify V3 validation-only dashboard metrics render without test-set claims
        info_msgs = [i.value for i in at.info]
        self.assertTrue(any("test_set_evaluated: false" in m for m in info_msgs))
        metric_labels = [m.label for m in at.metric]
        self.assertIn("Validation Accuracy", metric_labels)
        self.assertIn("Validation Macro F1", metric_labels)
        self.assertIn("Validation Macro PR-AUC", metric_labels)

    def test_prediction_history_and_batch_demo(self) -> None:
        at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=60)
        at.run()

        # Run one individual prediction -> populates session history
        next(b for b in at.button if "Predict" in b.label).click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["history"]), 1)

        # Clear history
        next(b for b in at.button if "Clear History" in b.label).click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["history"]), 0)

        # Run demo batch prediction
        next(b for b in at.button if "Demo Batch" in b.label).click().run()
        self.assertFalse(at.exception)
        batch_df = at.session_state["batch_result"]
        self.assertIsNotNone(batch_df)
        self.assertEqual(len(batch_df), 15)
        self.assertTrue(batch_df["match"].all())
        self.assertEqual(at.session_state["batch_source"], "Demo Batch (samples.csv)")

        # Unrelated rerun (predicting in Tab 1) preserves demo batch result and source
        next(b for b in at.button if "Predict" in b.label).click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["batch_source"], "Demo Batch (samples.csv)")
        self.assertEqual(len(at.session_state["batch_result"]), 15)

    def test_load_example_and_predict_normal_and_shadowing(self) -> None:
        for target_cls in ("Normal", "Shadowing"):
            with self.subTest(target_cls=target_cls):
                at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=60)
                at.run()

                at.selectbox[0].select(target_cls).run()
                load_btn = next(b for b in at.button if "Load" in b.label)
                load_btn.click().run()
                self.assertFalse(at.exception)

                pred_btn = next(b for b in at.button if "Predict" in b.label)
                pred_btn.click().run()
                self.assertFalse(at.exception)

                success_msgs = [s.value for s in at.success]
                self.assertTrue(
                    any(target_cls in msg for msg in success_msgs),
                    f"Expected {target_cls} match banner in {success_msgs}",
                )

    def test_manual_edit_clears_stale_loaded_class(self) -> None:
        at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=60)
        at.run()

        at.selectbox[0].select("Normal").run()
        next(b for b in at.button if "Load" in b.label).click().run()

        # Manually edit irradiance to a clearly different reading
        at.number_input[0].set_value(955.724).run()
        next(b for b in at.button if "Predict" in b.label).click().run()
        self.assertFalse(at.exception)

        # Should NOT falsely display "matches/does not match true class: Normal"
        all_banners = [s.value for s in at.success] + [e.value for e in at.error]
        self.assertFalse(
            any("true class" in msg for msg in all_banners),
            f"Stale loaded_class banner appeared after manual edit: {all_banners}",
        )

    def test_works_without_samples_csv(self) -> None:
        samples_path = Path(BASE_DIR / "samples.csv")
        backup_path = Path(BASE_DIR / "samples.csv.bak_test")
        os.rename(samples_path, backup_path)
        try:
            at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=60)
            at.run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.number_input), 6)

            next(b for b in at.button if "Predict" in b.label).click().run()
            self.assertFalse(at.exception)
            self.assertTrue(any("Short-Circuit" in m.value for m in at.markdown))
        finally:
            if backup_path.exists():
                os.rename(backup_path, samples_path)


if __name__ == "__main__":
    unittest.main()
