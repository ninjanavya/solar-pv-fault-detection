"""CLI script for single-observation Solar PV fault prediction."""

from pv_fault import BASE_DIR, DEFAULT_VALUES, load_assets, predict_fault


def main() -> None:
    model, scaler = load_assets(BASE_DIR)
    result = predict_fault(model, scaler, DEFAULT_VALUES)

    print("\nSolar PV Fault Prediction")
    print("-------------------------")
    print("Predicted Class:", result.predicted_class)
    print(f"Confidence: {result.confidence_pct:.2f} %")


if __name__ == "__main__":
    main()
