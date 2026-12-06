"""CLI script for single-observation Solar PV fault prediction (supports V3, V2, and V1)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from pv_fault import (
    BASE_DIR,
    DEFAULT_VALUES,
    FEATURES,
    load_assets,
    load_v3_assets,
    predict_fault,
)


def load_model_for_version(version: str = "v3", base_dir: Path = BASE_DIR) -> tuple[Any, Any]:
    """Load model and scaler artifacts for the requested version ('v3', 'v2', or 'v1')."""
    if version == "v3":
        return load_v3_assets(base_dir)
    if version == "v2":
        return load_assets(
            base_dir,
            model_filename="solar_pv_ann_v2.keras",
            scaler_filename="solar_pv_scaler_v2.pkl",
        )
    if version == "v1":
        return load_assets(base_dir)
    raise ValueError(f"Unsupported model version '{version}'; expected 'v1', 'v2', or 'v3'.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-observation Solar PV fault prediction")
    parser.add_argument(
        "--version",
        choices=("v3", "v2", "v1"),
        default="v3",
        help="Model version to run (default: v3 11-feature engineered ANN; v1 preserves legacy 6-feature CLI).",
    )
    for feat in FEATURES:
        parser.add_argument(
            f"--{feat}",
            type=float,
            default=DEFAULT_VALUES[feat],
            help=f"Sensor value for {feat} (default: {DEFAULT_VALUES[feat]})",
        )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    model, scaler = load_model_for_version(args.version, BASE_DIR)
    sensor_values = {feat: getattr(args, feat) for feat in FEATURES}
    result = predict_fault(model, scaler, sensor_values)

    print(f"\nSolar PV Fault Prediction ({args.version.upper()})")
    print("-" * 32)
    print("Predicted Class:", result.predicted_class)
    print(f"Confidence: {result.confidence_pct:.2f} %")


if __name__ == "__main__":
    main()
