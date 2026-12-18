from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

DATA_FILE = Path("data/processed/context_dataset.csv")
OUTPUT_DIR = Path("reports/figures")

def run_eda():
    df = pd.read_csv(DATA_FILE)

    if df.empty:
        raise ValueError("Dataset is empty.")

    required_columns = ["context", "mention", "entity_name", "wikidata_id"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing column: {column}")

    print("\n||=== DATASET INFO ===||")
    print(f"Liczba rekordów: {len(df):,}")
    print(f"Liczba unikalnych encji: {df['wikidata_id'].nunique():,}")
    print(f"Liczba unikalnych wzmianek: {df['mention'].nunique():,}")

    print("\n||=== PRZYKŁADOWE REKORDY ===||")
    print(df[["context", "mention", "entity_name", "wikidata_id"]].head(5).to_string(index=False))

    entity_counts = (
        df.groupby("wikidata_id").agg(
            entity_name=("entity_name", "first"),
            count=("wikidata_id", "size")
        ).reset_index().sort_values("count", ascending=False)
    )

    print("\n||=== TOP 10 ENCJI ===||")
    print(entity_counts.head(10).to_string(index=False))

    print("\n||=== STATYSTYKI WYSTĄPIEŃ ENCJI ===||")
    print(entity_counts["count"].describe())

    context = (
        df["context"]
        .fillna("")
        .str.replace("<MENTION>", "", regex=False)
        .str.replace("</MENTION>", "", regex=False)
    )

    context_lengths = context.str.split().str.len()

    print("\n||=== STATYSTYKI DŁUGOŚCI KONTEKSTÓW ===||")
    print(context_lengths.describe())

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    top20 = entity_counts.head(20).sort_values("count")

    plt.figure(figsize=(12, 8))

    plt.barh(
        top20["entity_name"],
        top20["count"]
    )

    plt.title("Top 20 najczęstszych encji")
    plt.xlabel("Liczba wystąpień")
    plt.ylabel("Encja")

    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "top20_entities.png", dpi=300)

    plt.close()

    max_count = int(entity_counts["count"].max())
    plt.figure(figsize=(10, 6))

    plt.hist(
        entity_counts['count'],
        bins=np.arange(0.5, max_count + 1.5, 1),
        log=True
    )

    plt.title("Rozkład liczby wystąpień encji")
    plt.xlabel("Liczba wystąpień")
    plt.ylabel("Liczba encji (skala logarytmiczna)")

    plt.xticks(range(1, max_count + 1))
    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "entity_frequency_distribution.png", dpi=300)

    plt.close()

    plt.figure(figsize=(10, 6))

    plt.hist(
        context_lengths,
        bins=50
    )

    plt.title("Rozkład długości kontekstów")
    plt.xlabel("Liczba słów w kontekście")
    plt.ylabel("Liczba przykładów")

    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "context_length_distribution.png", dpi=300)

    plt.close()

    print("\nWykresy zapisane w reports/figures/")

if __name__ == "__main__":
    run_eda()