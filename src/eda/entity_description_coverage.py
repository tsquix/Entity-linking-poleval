import bz2
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

DATA_FILE = Path("data/processed/context_dataset.csv")
ENTITIES_FILE = Path("data/raw/entities.jsonl.bz2")

OUTPUT_FILE = Path("reports/entity_description_coverage.csv")
FIGURES_DIR = Path("reports/figures")


def get_polish_value(entity, field):
    value = entity.get(field)

    if isinstance(value, dict):
        value = value.get("pl")

    if isinstance(value, dict):
        value = value.get("value") or value.get("text")

    if isinstance(value, str):
        return value.strip()

    return ""


def run_coverage_analysis():
    print("Loading context dataset...")

    df = pd.read_csv(DATA_FILE)

    required_columns = ["wikidata_id", "entity_name"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing column: {column}")

    if df.empty:
        raise ValueError("Context dataset is empty.")

    df = df.dropna(subset=["wikidata_id"]).copy()
    df["wikidata_id"] = df["wikidata_id"].astype(str).str.strip()

    entity_names = (
        df.drop_duplicates("wikidata_id")
        .set_index("wikidata_id")["entity_name"]
        .to_dict()
    )

    entity_ids = set(entity_names.keys())

    print(f"Unique entities in dataset: {len(entity_ids):,}")
    print("\nReading Wikidata file...")

    metadata = {}
    invalid_lines = 0

    with bz2.open(ENTITIES_FILE, "rt", encoding="utf-8") as file:
        for line in file:
            try:
                entity = json.loads(line)

                entity_id = entity.get("id")

                if entity_id not in entity_ids:
                    continue

                if entity_id in metadata:
                    continue

                metadata[entity_id] = {
                    "polish_label": get_polish_value(entity, "labels"),
                    "polish_description": get_polish_value(entity, "wiki")
                }

            except (json.JSONDecodeError, AttributeError):
                invalid_lines += 1

    print(f"Entities found in Wikidata: {len(metadata):,}")
    print(f"Invalid JSON lines: {invalid_lines:,}")

    results = []

    for entity_id in entity_ids:
        entity_metadata = metadata.get(entity_id, {})

        polish_label = entity_metadata.get("polish_label", "")
        polish_description = entity_metadata.get("polish_description", "")

        results.append({
            "wikidata_id": entity_id,
            "entity_name": entity_names[entity_id],
            "polish_label": polish_label,
            "polish_description": polish_description,
            "has_polish_label": bool(polish_label),
            "has_polish_description": bool(polish_description),
            "has_both": bool(polish_label and polish_description)
        })

    results_df = pd.DataFrame(results)

    total = len(results_df)

    if total == 0:
        raise ValueError("No valid entities found in dataset.")

    found = results_df["wikidata_id"].isin(metadata).sum()
    labels = results_df["has_polish_label"].sum()
    descriptions = results_df["has_polish_description"].sum()
    both = results_df["has_both"].sum()


    print("\n||=== ENTITY DESCRIPTION COVERAGE ===||")
    print(f"Total unique entities: {total:,}")
    print(f"Entities found in Wikidata: {found:,}")
    print(f"Entities with Polish label: {labels:,}")
    print(f"Entities with Polish description: {descriptions:,}")
    print(f"Entities with both label and description: {both:,}")

    print("\n||=== COVERAGE PERCENTAGES ===||")
    print(f"Wikidata coverage: {found / total * 100:.2f}%")
    print(f"Polish label coverage: {labels / total * 100:.2f}%")
    print(f"Polish description coverage: {descriptions / total * 100:.2f}%")
    print(f"Full coverage (label + description): {both / total * 100:.2f}%")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

    print(f"\nCoverage report saved to: {OUTPUT_FILE}")

    coverage_data = {
        "Only label": (
            results_df["has_polish_label"]
            & ~results_df["has_polish_description"]
        ).sum(),
        "Only description": (
            ~results_df["has_polish_label"]
            & results_df["has_polish_description"]
        ).sum(),
        "Label + description": both,
        "Neither": (
            ~results_df["has_polish_label"]
            & ~results_df["has_polish_description"]
        ).sum()
    }


    plt.figure(figsize=(10, 6))

    plt.bar(
        coverage_data.keys(),
        coverage_data.values()
    )

    plt.title("Polish Entity Metadata Coverage")
    plt.xlabel("Available metadata")
    plt.ylabel("Number of entities")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "entity_description_coverage.png",
        dpi=300
    )

    plt.close()

    print("\nChart saved to reports/figures/entity_description_coverage.png")


if __name__ == "__main__":
    run_coverage_analysis()