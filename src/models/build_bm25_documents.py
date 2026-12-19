import bz2
import json

ENTITY_FILE = "data/raw/entities.jsonl.bz2"


def get_polish_value(entity, field):

    value = entity.get(field, {})

    if isinstance(value, dict):
        value = value.get("pl", "")

    if isinstance(value, dict):
        value = value.get("value") or value.get("text") or ""

    if isinstance(value, str):
        return value.strip()

    return ""


def build_entity_documents():

    entity_documents = {}

    with bz2.open(
        ENTITY_FILE,
        "rt",
        encoding="utf-8"
    ) as f:

        for line_number, line in enumerate(f, start=1):
            try:
                entity = json.loads(line)

            except json.JSONDecodeError:
                print(f"Invalid JSON at line: {line_number}")
                continue

            entity_id = entity.get("id")

            if not entity_id:
                continue

            label_pl = get_polish_value(
                entity,
                "labels"
            )

            wiki_pl = get_polish_value(
                entity,
                "wiki"
            )

            text = f"{label_pl} {wiki_pl}".strip()

            if not text:
                continue

            entity_documents[entity_id] = text 

            if line_number % 500_000 == 0:
                print(f"Processed: {line_number:,}")

    print("\nEntity documents: ")
    print(f"{len(entity_documents):,}")

    return entity_documents

if __name__ == "__main__":

    entity_documents = build_entity_documents()
    
    examples = [
        "Q31",
        "Q23",
        "Q36"
    ]

    for entity_id in examples:

        print(f"\n{entity_id}:")

        print(entity_documents.get(entity_id, "Not found"))