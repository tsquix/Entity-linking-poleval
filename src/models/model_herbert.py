import json

import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

import wandb

MODEL_NAME = "allegro/herbert-base-cased"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)
model.eval()


def get_embedding(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )

    with torch.no_grad():
        outputs = model(**inputs)

    embedding = outputs.last_hidden_state[:, 0, :].squeeze(0)
    return embedding


def extract_window(context, mention, window_size=250):

    context_lower = context.lower()
    mention_lower = mention.lower()

    start = context_lower.find(mention_lower)

    if start == -1:
        return context[:500]

    end = start + len(mention)
    left = max(0, start - window_size)
    right = end + window_size

    return context[left:right]


def parse_candidates(raw_candidates):
    if pd.isna(raw_candidates) or raw_candidates == "":
        return []

    return raw_candidates.split("|")


def load_entity_labels(jsonl_path, needed_ids):
    result = {}

    with open(jsonl_path, encoding="utf-8") as entities:
        for line in entities:
            entity = json.loads(line)
            if entity["id"] in needed_ids:
                result[entity["id"]] = entity["labels"].get("pl")

    return result


def rank_candidates(context_text, candidate_ids, id_to_label):
    results = []
    emb1 = get_embedding(context_text)
    for candidate_id in candidate_ids:
        label = id_to_label.get(candidate_id)
        if label:
            emb2 = get_embedding(label)
            results.append(
                (
                    candidate_id,
                    torch.nn.functional.cosine_similarity(emb1, emb2, dim=0).item(),
                )
            )
    return sorted(results, key=lambda x: x[1], reverse=True)


def min_max_normalize(scores_dict):
    if not scores_dict:
        return {}
    minDict = min(scores_dict.values())
    maxDict = max(scores_dict.values())

    def normalize(score):
        if minDict == maxDict:
            return 1
        return (score - minDict) / (maxDict - minDict)

    return {cand_id: normalize(score) for cand_id, score in scores_dict.items()}


def custom_rank_candidates(
    cand_list,
    herbert_scores,
    popularity_scores,
    bm25_scores,
    alpha=0.4,
    beta=0.3,
    gamma=0.3,
):
    results = []
    for cand_id in cand_list:
        herbert_score = herbert_scores.get(cand_id, 0)
        pop_score = popularity_scores.get(cand_id, 0)
        bm25_score = bm25_scores.get(cand_id, 0)

        final_score = alpha * herbert_score + beta * pop_score + gamma * bm25_score

        results.append((cand_id, final_score))

    return sorted(results, key=lambda x: x[1], reverse=True)


if __name__ == "__main__":
    df = pd.read_csv("data/processed/sample_candidates.csv")

    sample_df = df.head(50)

    wandb.init(
        project="tsquix-wsei-krak-w",
        name="herbert-baseline-test",
        config={
            "model": MODEL_NAME,
            "window_size": 250,
            "sample_size": len(sample_df),
            "alpha": 0.4,
            "beta": 0.3,
            "gamma": 0.3,
        },
    )
    needed_ids = set()
    for raw in sample_df["candidate_ids"]:
        needed_ids.update(parse_candidates(raw))

    id_to_label = load_entity_labels("data/entities.jsonl", needed_ids)

    correct = 0
    total = 0

    for _, row in sample_df.iterrows():
        candidates = parse_candidates(row["candidate_ids"])
        window = extract_window(row["context"], row["mention"])
        ranked = rank_candidates(window, candidates, id_to_label)

        if not ranked:
            top_1_id = None
            top_1_score = None
            top_1_label = None
        else:
            top_1_id = ranked[0][0]
            top_1_score = ranked[0][1]
            top_1_label = id_to_label.get(top_1_id)

        true_id = row["true_wikidata_id"]

        print(row["mention"], top_1_id, top_1_label, top_1_score, true_id)

        total += 1
        if top_1_id == true_id:
            correct += 1

    accuracy = 100 * correct / total
    print(f"Accuracy {accuracy:.2f}% ({correct}/{total})")
    wandb.log(
        {
            "accuracy_at_1": accuracy,
            "correct": correct,
            "total": total,
        }
    )
    wandb.finish()
