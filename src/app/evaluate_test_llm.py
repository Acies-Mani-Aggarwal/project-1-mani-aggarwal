
from pathlib import Path

import joblib
import pandas as pd

from app.metrics import calculate_metrics

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"


def main():
    model_path = MODEL_DIR / "baseline.joblib"
    data_path = DATA_DIR / "test_llm.csv"

    print(f"Loading model: {model_path}")
    model = joblib.load(model_path)

    print(f"Loading dataset: {data_path}")
    df = pd.read_csv(data_path)

    X = df["text"].fillna("")
    y = df["label"]

    print("Predicting labels...")
    predictions = model.predict(X)

    results = calculate_metrics(y, predictions)

    print("\nTest LLM Results")
    print("-" * 20)
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Macro F1: {results['macro_f1']:.4f}")

    print("\nPer-class Metrics:")
    for label, metrics in results["per_class"].items():
        print(
            f"{label}: "
            f"Precision={metrics['precision']:.4f}, "
            f"Recall={metrics['recall']:.4f}, "
            f"F1={metrics['f1-score']:.4f}"
        )

    print("\nConfusion Matrix:")
    print(results["confusion_matrix"])


if __name__ == "__main__":
    main()
