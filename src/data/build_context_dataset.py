import bz2
import csv
import random
from pathlib import Path


RAW_FILE = "data/raw/tokens-with-entities.tsv.bz2"
OUTPUT_FILE = "data/processed/context_dataset.csv"

WINDOW_SIZE = 20

MAX_SAMPLES_PER_ENTITY = 20
MAX_TOTAL_SAMPLES = 100_000

SEED = 1234

def process_document(doc_id, tokens, annotations):
    rows = []
    i = 0

    while i < len(tokens):
        entity_name, wikidata_id = annotations[i]

        if wikidata_id == "_":
            i += 1
            continue

        start_idx = i
        end_idx = i

        while(end_idx + 1 < len(tokens) and annotations[end_idx + 1] == (entity_name, wikidata_id)):
            end_idx += 1

        left = max(0, start_idx - WINDOW_SIZE)
        right = min(len(tokens), end_idx + WINDOW_SIZE + 1)

        left_context = tokens[left:start_idx]
        entity_tokens = tokens[start_idx:end_idx + 1]
        right_context = tokens[end_idx + 1:right]

        mention = " ".join(entity_tokens)

        context = (
            " ".join(left_context)
            + " <MENTION> "
            + mention
            + " </MENTION> "
            + " ".join(right_context)
        ).strip()

        rows.append(
            {
                "doc_id": doc_id,
                "context": context,
                "mention": mention,
                "entity_name": entity_name,
                "wikidata_id": wikidata_id,
                "mention_start": start_idx,
                "mention_end": end_idx,
            }
        )

        i = end_idx + 1

    return rows

def add_to_reservoir(row, reservoirs, entity_counts, rng):
    wikidata_id = row["wikidata_id"]

    if wikidata_id not in reservoirs:
        reservoirs[wikidata_id] = []
        entity_counts[wikidata_id] = 0

    entity_counts[wikidata_id] += 1

    current_count = entity_counts[wikidata_id]
    entity_samples = reservoirs[wikidata_id]

    if len(entity_samples) < MAX_SAMPLES_PER_ENTITY:
        entity_samples.append(row)
    else:
        random_index = rng.randrange(current_count)

        if random_index < MAX_SAMPLES_PER_ENTITY:
            entity_samples[random_index] = row

def build_context_dataset():

    Path("data/processed").mkdir(
        parents=True,
        exist_ok=True
    )

    rng = random.Random(SEED)

    reservoirs = {}
    entity_counts = {}

    current_doc_id = None
    current_tokens = []
    current_annotations = []

    processed_docs = 0
    processed_rows = 0

    print("Building context dataset...")
    print("Reading the entire TSV file...")

    with bz2.open(RAW_FILE, "rt", encoding="utf-8") as file:
        for line in file:

            processed_rows += 1
            parts = line.rstrip("\r\n").split("\t")

            if len(parts) != 5:
                continue

            doc_id, token, flag, entity_name, wikidata_id = parts

            if current_doc_id is None:
                current_doc_id = doc_id

            if doc_id != current_doc_id:

                document_rows = process_document(
                        current_doc_id,
                        current_tokens,
                        current_annotations
                    )

                for row in document_rows:
                    add_to_reservoir(
                        row,
                        reservoirs,
                        entity_counts,
                        rng
                    )

                processed_docs += 1

                current_doc_id = doc_id
                current_tokens = []
                current_annotations = []

            current_tokens.append(token)

            if wikidata_id != "_":
                current_annotations.append((entity_name, wikidata_id))
            else:
                current_annotations.append(("_", "_"))

            if processed_rows % 1_000_000 == 0:
                print(
                    f"Processed rows: {processed_rows:,} | "
                    f"Documents: {processed_docs:,}"
                )

        if current_doc_id is not None:
            document_rows = process_document(
                    current_doc_id,
                    current_tokens,
                    current_annotations,
            )

            for row in document_rows:
                add_to_reservoir(
                    row,
                    reservoirs,
                    entity_counts,
                    rng
                )

            processed_docs += 1

    sampled_rows = []

    for entity_samples in reservoirs.values():
        sampled_rows.extend(entity_samples)

    if len(sampled_rows) > MAX_TOTAL_SAMPLES:
        sampled_rows = rng.sample(
            sampled_rows,
            MAX_TOTAL_SAMPLES
        )

    sampled_rows.sort(
        key=lambda row: (
            row["doc_id"],
            row["mention_start"],
            row["wikidata_id"]
        )
    )

    fieldnames = [
        "doc_id",
        "context",
        "mention",
        "entity_name",
        "wikidata_id",
        "mention_start",
        "mention_end"
    ]

    original_count = len(sampled_rows)
    sampled_rows = [row for row in sampled_rows if row["mention"].strip().lower() not in ("", "nan", "none", "_")
                    and row["entity_name"].strip().lower() not in ("", "nan", "none", "_")]
    removed_count = original_count - len(sampled_rows)

    print(f"Removed incomplete records: {removed_count}")

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sampled_rows)


    print("\n" + "=" * 60)
    print(f"CONTEXT DATASET GENERATED")
    print("=" * 60)

    print(f"Processed rows: {processed_rows:,}")
    print(f"Processed documents: {processed_docs:,}")
    print(f"Unique entities: {len(reservoirs):,}")
    print(f"Generated examples: {len(sampled_rows):,}")
    print(f"Output file: {OUTPUT_FILE}")


if __name__ == "__main__":
    build_context_dataset()
