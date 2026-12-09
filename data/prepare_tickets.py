
"""Download and prepare the Bitext customer support dataset.

Creates:
    train.csv
    val.csv
    test.csv
    test_llm.csv

The label column is the high-level category.
The intent column contains the finer-grained classification.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

HERE = Path(__file__).parent
HF_ID = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
SEED = 42
LLM_SAMPLE = 500


def load_raw() -> pd.DataFrame:
    """Load the original dataset from Hugging Face."""
    from datasets import load_dataset

    return load_dataset(HF_ID, split="train").to_pandas()


def prepare(raw: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Clean, deduplicate, and split the dataset."""

    # Select and rename the required columns.
    df = raw.rename(
        columns={
            "instruction": "text",
            "category": "label",
        }
    )[["text", "label", "intent"]]

    # Remove rows with missing values.
    df = df.dropna().copy()

    # Normalize text only for duplicate detection.
    # Original text is preserved for model training.
    df["normalized_text"] = (
        df["text"].str.strip().str.lower()
    )

    # Remove duplicate normalized texts.
    # Previous analysis confirmed zero conflicting labels.
    df = (
        df.drop_duplicates(
            subset="normalized_text",
            keep="first",
        )
        .drop(columns="normalized_text")
        .reset_index(drop=True)
    )

    # Split into 70% training and 30% remaining data.
    train, rest = train_test_split(
        df,
        test_size=0.30,
        stratify=df["label"],
        random_state=SEED,
    )

    # Split remaining data equally into validation and test.
    val, test = train_test_split(
        rest,
        test_size=0.50,
        stratify=rest["label"],
        random_state=SEED,
    )

    # Create a stratified 500-record sample for LLM evaluation.
    if len(test) > LLM_SAMPLE:
        test_llm, _ = train_test_split(
            test,
            train_size=LLM_SAMPLE,
            stratify=test["label"],
            random_state=SEED,
        )
    else:
        test_llm = test.copy()

    return {
        "train": train,
        "val": val,
        "test": test,
        "test_llm": test_llm,
    }


def main() -> None:
    """Prepare datasets and save them as CSV files."""

    print("Starting dataset preparation...")

    raw = load_raw()
    print(f"Original dataset: {len(raw)} rows")

    splits = prepare(raw)

    for name, part in splits.items():
        output_path = HERE / f"{name}.csv"
        part.to_csv(output_path, index=False)

        print(f"{name:9s} {len(part):6d} rows")

    print(
        "Labels:",
        sorted(splits["train"]["label"].unique()),
    )

    print("\nDataset preparation completed successfully!")


if __name__ == "__main__":
    main()
