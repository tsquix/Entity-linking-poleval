from pathlib import Path
import random
import numpy as np
import pandas as pd 
from sklearn.model_selection import GroupShuffleSplit

SEED = 1234

INPUT_FILE = Path("data/processed/context_dataset.csv")
OUTPUT_DIR = Path("data/processed")

TRAIN_RATIO = 0.6
VAL_RATIO = 0.2
TEST_RATIO = 0.2

def set_seeds():
    random.seed(SEED)
    np.random.seed(SEED)

    try:
        import torch

        torch.manual_seed(SEED)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)

    except ImportError:
        print("PyTorch is not installed. Skipping torch seed.")


def create_split():
    set_seeds()

    print("Loading dataset...")
    df = pd.read_csv(INPUT_FILE)

    required_columns = ["doc_id", "wikidata_id"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Dataset must contain {column} column.")

        if df[column].isna().any():
            raise ValueError(f"Dataset contains missing values in {column}.")

    print(f"Rows: {len(df):,}")
    print(f"Unique entities: {df['wikidata_id'].nunique():,}")    

    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_RATIO,
        random_state=SEED
    )

    train_val_indices, test_indices = next(
        first_split.split(df, groups=df["doc_id"])
    )

    train_val_df = df.iloc[train_val_indices].copy()
    test_df = df.iloc[test_indices].copy()

    secound_split = GroupShuffleSplit(
        n_splits=1,
        test_size=VAL_RATIO / (TRAIN_RATIO + VAL_RATIO),
        random_state=SEED + 1
    )

    train_indices, val_indicies = next(
        secound_split.split(
            train_val_df,
            groups=train_val_df["doc_id"]
        )
    )

    train_df = train_val_df.iloc[train_indices].copy()
    val_df = train_val_df.iloc[val_indicies].copy()

    train_docs = set(train_df["doc_id"])
    val_dosc = set(val_df["doc_id"])
    test_docs = set(test_df["doc_id"])

    if train_docs & val_dosc:
        raise ValueError("Document leakage between train and validation.")

    if train_docs & test_docs:
        raise ValueError("Document leakage between train and test.")

    if val_dosc & test_docs:
        raise ValueError("Document leakage between validation and test.")

    if len(train_df) + len(val_df) + len(test_df) != len(df):
        raise ValueError("Some records are missing or duplicated.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
    val_df.to_csv(OUTPUT_DIR / "val.csv", index=False)
    test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

    total = len(df)
   
    print("\nSplit completed")

    print(f"Train: {len(train_df):,} "
          f"({len(train_df) / total:.2%})"      
    )
    print(f"Validation: {len(val_df):,} "
          f"({len(val_df) / total:.2%})"
    )
    print(f"Test: {len(test_df):,} "
          f"({len(test_df) / total:.2%})"
    )

    print("\nUnique documents in each split:")
    print(f"Train: {len(train_docs):,}")
    print(f"Validation: {len(val_dosc):,}")
    print(f"Test: {len(test_docs):,}")

    print("\nDocument overlap:")
    print(f"Train / Validation: {len(train_docs & val_dosc)}")
    print(f"Train / Test: {len(train_docs & test_docs)}")
    print(f"Validation / Test: {len(val_dosc & test_docs)}")

    print("\nUnique entities in each split:")
    print(f"Train: {train_df['wikidata_id'].nunique():,}")
    print(f"Validation: {val_df['wikidata_id'].nunique():,}")
    print(f"Test: {test_df['wikidata_id'].nunique():,}")

    print("\nFiles saved:")
    print(OUTPUT_DIR / "train.csv")
    print(OUTPUT_DIR / "val.csv")
    print(OUTPUT_DIR / "test.csv")

if __name__ == "__main__":
    create_split()