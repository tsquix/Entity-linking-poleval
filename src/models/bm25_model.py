import bz2
import json
from collections import defaultdict

import pandas as pd
from rank_bm25 import BM25Okapi

from build_bm25_documents import (
    build_entity_documents,
    get_polish_value
)

ENTITY_FILE = "data/raw/entities.jsonl.bz2"
CONTEXT_FILE = "data/processed/context_dataset.csv"


def build_candidate_index():

    candidate_index = defaultdict(list)

    print("Loading candidate labels...")

    with bz2.open(
        ENTITY_FILE,
        "rt",
        encoding="utf-8"
    ) as f:

        for line_number, line in enumerate(f, start=1):
            try:
                entity = json.loads(line)

            except json.JSONDecodeError:
                continue

            entity_id = entity.get("id")

            if not entity_id:
                continue

            label = get_polish_value(
                entity,
                "labels"
            )

            if label:
                candidate_index[label.lower()].append(entity_id)

            if line_number % 500_000 == 0:
                print(f"Processed: {line_number:,}")

    print(f"Candidate labels: {len(candidate_index):,}")

    return candidate_index

def predict_simple(
        context, 
        mention,
        candidate_index,
        entity_documents
):

    candidates = candidate_index.get(
        mention.lower().strip(),
        []
    )

    if not candidates:
        return None

    candidate_ids = []
    candidate_texts = []

    for candidate_id in candidates:

        text = entity_documents.get(
            candidate_id,
            ""
        )

        if not text.strip():
            continue

        candidate_ids.append(candidate_id)

        candidate_texts.append(text.lower().split())

    if not candidate_texts:
        return None

    bm25 = BM25Okapi(
        candidate_texts
    )

    context = (
        context
        .replace("<MENTION>", "")
        .replace("</MENTION>", "")
        .lower()
    )

    scores = bm25.get_scores(
        context.split()
    )

    best_idx = scores.argmax()

    return candidate_ids[best_idx]


def evaluate_sample():

    print("Building candidate index...")

    candidate_index = build_candidate_index()

    print("\nBuilding entity documents...")

    entity_documents = build_entity_documents()

    print("\nLoading context dataset...")

    df = pd.read_csv(CONTEXT_FILE)

    sample = df.head(1000)

    correct = 0

    for _, row in sample.iterrows():

        prediction = predict_simple(
            row["context"],
            row["mention"],
            candidate_index,
            entity_documents
        )

        if prediction == row["wikidata_id"]:
            correct += 1

    sample_accuracy = correct / len(sample)

    print("\n||=== BM25 SAMPLE RESULTS ===||")

    print(f"Test examples: {len(sample):,}")
    print(f"Correct predictions: {correct:,}")
    print(f"Sample accuracy: {sample_accuracy:.4f}")


if __name__ == "__main__":
    evaluate_sample()