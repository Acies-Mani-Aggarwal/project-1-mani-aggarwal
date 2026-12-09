
import pandas as pd

df = pd.read_csv("data/train.csv")

print("LABEL COUNTS")
print(df["label"].value_counts().sort_index())

print("\n10 RANDOM MESSAGES PER LABEL")
for label in sorted(df["label"].unique()):
    examples = (
        df[df["label"] == label]
        .sample(n=10, random_state=42)
    )

    print(f"\n{'=' * 70}")
    print(f"LABEL: {label}")
    print("=" * 70)

    for i, row in enumerate(examples.itertuples(index=False), start=1):
        print(f"{i}. {row.text}")
