import pandas as pd

from metrics import (
    accuracy,
    coverage,
    mrr_at_1
)

TRAIN_FILE = "data/processed/train.csv"
TEST_FILE = "data/processed/test.csv"


def build_baseline_mapping():

    train_df = pd.read_csv(TRAIN_FILE)

    mention_popularity = (
        train_df.groupby(
            ["mention", "wikidata_id"]
        )
        .size()
        .reset_index(name="count")
    )

    baseline_mapping = (
        mention_popularity
        .sort_values(
            "count",
            ascending=False,
            kind="stable"
        )
        .drop_duplicates(
            subset=["mention"]
        )
    )

    return dict(
        zip(
            baseline_mapping["mention"],
            baseline_mapping["wikidata_id"]
        )
    )


def evaluate():

    print("Building baseline...")

    baseline = build_baseline_mapping()

    print(f"Baseline mappings: {len(baseline):,}")

    print("\nLoading test set...")

    test_df = pd.read_csv(TEST_FILE)

    y_true = test_df["wikidata_id"].tolist()

    predictions = test_df["mention"].map(baseline)

    predictions = (
        predictions
        .astype(object)
        .where(predictions.notna(), None)
    )

    y_pred = predictions.tolist()

    print("\n||=== BASELINE RESULTS ===||")

    print(f"Test examples: {len(test_df):,}")
    print(f"Predictions: {sum(p is not None for p in y_pred):,}")

    print("\nAccuracy:", accuracy(y_true, y_pred))
    print("Coverage:", coverage(y_true, y_pred))
    print("MRR@1:", mrr_at_1(y_true, y_pred))

if __name__ == "__main__":
    evaluate()