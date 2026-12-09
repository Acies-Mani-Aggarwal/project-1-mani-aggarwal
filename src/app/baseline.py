
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.metrics import calculate_metrics

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"


def load_data():
    """Load training, validation, and test datasets."""

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    X_train = train_df["text"].fillna("")
    y_train = train_df["label"]

    X_val = val_df["text"].fillna("")
    y_val = val_df["label"]

    X_test = test_df["text"].fillna("")
    y_test = test_df["label"]

    return X_train, y_train, X_val, y_val, X_test, y_test


def build_model():
    """Build the TF-IDF and Logistic Regression pipeline."""

    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    max_features=50000,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )


def evaluate_model(model, X, y, dataset_name):
    """Evaluate the model and print classification metrics."""

    predictions = model.predict(X)
    results = calculate_metrics(y, predictions)

    print(f"\n{dataset_name} Results")
    print("-" * (len(dataset_name) + 8))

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

    return results


def main():
    """Train, evaluate, and save the baseline model."""

    (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
    ) = load_data()

    print("Building baseline model...")

    model = build_model()

    print("Training model...")
    model.fit(X_train, y_train)

    # Evaluate on validation data.
    evaluate_model(
        model,
        X_val,
        y_val,
        "Validation",
    )

    # Evaluate on untouched test data.
    evaluate_model(
        model,
        X_test,
        y_test,
        "Test",
    )

    # Save trained model.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / "baseline.joblib"

    joblib.dump(model, model_path)

    print(f"\nModel saved to: {model_path}")


if __name__ == "__main__":
    main()
