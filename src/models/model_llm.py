import bz2
import json
import re
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import accuracy, coverage, mrr_at_1

try:
    import wandb
except ImportError:
    wandb = None

SEED = 1234
DATA_FILE = "data/processed/candidate_dataset.csv"
ENTITIES_FILE = "data/raw/entities.jsonl.bz2"
OUTPUT_DIR = Path("reports/llm_predictions")
OLLAMA_BASE_URL = "http://localhost:11434"
MODEL_NAME = "qwen2.5:3b"
SAMPLE_LIMIT = 50
USE_WANDB = False
WANDB_PROJECT = "poleval-2019-entity-linking"

np.random.seed(SEED)


def ensure_ollama_model(model_name: str = MODEL_NAME, base_url: str = OLLAMA_BASE_URL) -> None:
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=5) as resp:
            tags_data = json.loads(resp.read().decode("utf-8"))
            installed = [m.get("name", "") for m in tags_data.get("models", [])]
            if any(name == model_name or name.startswith(f"{model_name}:") for name in installed):
                return
    except urllib.error.URLError as exc:
        raise RuntimeError(
            "Serwer Ollama nie działa w tle. Uruchom aplikację Ollama i spróbuj ponownie."
        ) from exc

    print(f"Model '{model_name}' nie jest jeszcze pobrany. Pobieranie automatyczne...")
    req = urllib.request.Request(
        f"{base_url}/api/pull",
        data=json.dumps({"name": model_name, "stream": False}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        resp.read()
    print(f"Pobrano model '{model_name}'.")


def extract_window(context: str, mention: str, window_size: int = 250) -> str:
    if pd.isna(context):
        return ""
    context_str = str(context)
    if pd.isna(mention) or not str(mention).strip():
        return context_str[: window_size * 2]

    mention_str = str(mention)
    start = context_str.lower().find(mention_str.lower())
    if start == -1:
        return context_str[: window_size * 2]

    end = start + len(mention_str)
    left = max(0, start - window_size)
    right = min(len(context_str), end + window_size)
    return context_str[left:right]


def parse_candidates(raw_candidates) -> list[str]:
    if pd.isna(raw_candidates) or str(raw_candidates).strip() == "":
        return []
    seen: set[str] = set()
    result: list[str] = []
    for cid in str(raw_candidates).split("|"):
        cid = cid.strip()
        if cid and cid not in seen:
            seen.add(cid)
            result.append(cid)
    return result


def load_entity_info(entities_path: str, needed_ids: set[str]) -> dict[str, str]:
    if not needed_ids:
        return {}

    result: dict[str, str] = {}
    path = Path(entities_path)
    if not path.exists():
        fallback = Path("data/entities.jsonl")
        if fallback.exists():
            path = fallback
        else:
            raise FileNotFoundError(f"Nie znaleziono pliku encji: {entities_path}")

    opener = bz2.open if path.suffix == ".bz2" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            entity = json.loads(line)
            eid = entity.get("id")
            if eid in needed_ids:
                label = entity.get("labels", {}).get("pl") or eid
                desc = entity.get("descriptions", {}).get("pl")
                wiki = entity.get("wiki", {}).get("pl")
                extra = desc or wiki
                result[eid] = f"{label} — {extra}" if extra else label
                if len(result) == len(needed_ids):
                    break
    return result


def build_prompt(
    window: str,
    mention: str,
    candidate_ids: list[str],
    id_to_info: dict[str, str],
    prompt_version: str = "v1",
) -> str:
    candidates_block = "\n".join(
        f"{idx}. {cid}: {id_to_info.get(cid, cid)}"
        for idx, cid in enumerate(candidate_ids, start=1)
    )

    if prompt_version == "v1":
        return (
            "Dopasuj wzmiankę w podanym fragmencie tekstu do odpowiedniej encji z Wikidanych.\n\n"
            f'Tekst: "{window}"\n'
            f'Wzmianka: "{mention}"\n\n'
            "Kandydaci:\n"
            f"{candidates_block}\n\n"
            "Uszereguj identyfikatory od najbardziej pasującego do najmniej pasującego.\n"
            "Zwróć WYŁĄCZNIE identyfikatory oddzielone przecinkami (np. Q11368, Q9135)."
        )

    if prompt_version == "v2":
        return (
            "Jesteś ekspertem od ujednoznaczniania encji (Entity Linking) w języku polskim.\n"
            "Zasady:\n"
            "1. Przeanalizuj dziedzinę i sens całego zdania, a nie tylko samo brzmienie słowa.\n"
            "2. Dopasuj opis kandydata do roli, jaką wzmianka pełni w kontekście.\n"
            "3. Odpowiedz wyłącznie listą identyfikatorów Q oddzielonych przecinkami, od najlepszego do najgorszego.\n\n"
            "Przykład:\n"
            'Tekst: "Skrypty automatyzujące przetwarzanie danych napisano w języku Python z użyciem biblioteki Pandas."\n'
            'Wzmianka: "Python"\n'
            "Kandydaci:\n"
            "1. Q271218: pyton — rodzaj węży z rodziny pytonów\n"
            "2. Q28865: Python — język programowania wysokiego poziomu\n"
            "Wynik: Q28865, Q271218\n\n"
            "Zadanie właściwe:\n"
            f'Tekst: "{window}"\n'
            f'Wzmianka: "{mention}"\n'
            "Kandydaci:\n"
            f"{candidates_block}\n"
            "Wynik:"
        )

    raise ValueError(f"Nieznana wersja promptu: {prompt_version}")


def query_ollama(
    prompt: str,
    model_name: str = MODEL_NAME,
    base_url: str = OLLAMA_BASE_URL,
    timeout: int = 45,
) -> str:
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_predict": 64,
            "seed": SEED,
        },
    }

    req = urllib.request.Request(
        f"{base_url}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("response", "").strip()
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"[WARN] Błąd zapytania do Ollamy: {exc}")
        return ""


def rerank_candidates(
    window: str,
    mention: str,
    candidate_ids: list[str],
    id_to_info: dict[str, str],
    model_name: str = MODEL_NAME,
    prompt_version: str = "v1",
) -> list[str]:
    if not candidate_ids:
        return []
    if len(candidate_ids) == 1:
        return candidate_ids

    prompt = build_prompt(window, mention, candidate_ids, id_to_info, prompt_version)
    raw_response = query_ollama(prompt, model_name=model_name)

    extracted_ids = re.findall(r"Q\d+", raw_response)
    allowed = set(candidate_ids)

    reranked: list[str] = []
    seen: set[str] = set()
    for cid in extracted_ids:
        if cid in allowed and cid not in seen:
            seen.add(cid)
            reranked.append(cid)

    for cid in candidate_ids:
        if cid not in seen:
            reranked.append(cid)

    return reranked


def predict_llm(
    df: pd.DataFrame,
    id_to_info: dict[str, str],
    model_name: str = MODEL_NAME,
    prompt_version: str = "v1",
) -> list[list[str]]:
    predictions: list[list[str]] = []
    total = len(df)

    for idx, (_, row) in enumerate(df.iterrows(), start=1):
        candidates = parse_candidates(row["candidate_ids"])
        window = extract_window(row["context"], row["mention"])
        ranked = rerank_candidates(
            window=window,
            mention=row["mention"],
            candidate_ids=candidates,
            id_to_info=id_to_info,
            model_name=model_name,
            prompt_version=prompt_version,
        )
        predictions.append(ranked)

        if idx % 10 == 0 or idx == total:
            print(f"[{prompt_version}] Przetworzono {idx}/{total}")

    return predictions


def save_predictions(
    path: Path,
    df: pd.DataFrame,
    y_true: list[str],
    y_pred: list[list[str]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "doc_id": str(doc_id),
            "mention": str(mention),
            "y_true": t,
            "y_pred": p,
        }
        for doc_id, mention, t, p in zip(df["doc_id"], df["mention"], y_true, y_pred)
    ]
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    ensure_ollama_model(MODEL_NAME)

    df = pd.read_csv(DATA_FILE)
    eval_df = df.head(SAMPLE_LIMIT).copy() if SAMPLE_LIMIT else df.copy()

    needed_ids: set[str] = set()
    for raw in eval_df["candidate_ids"]:
        needed_ids.update(parse_candidates(raw))

    print(f"Ładowanie opisów dla {len(needed_ids)} unikalnych kandydatów...")
    id_to_info = load_entity_info(ENTITIES_FILE, needed_ids)
    y_true = eval_df["true_wikidata_id"].astype(str).tolist()

    for version in ("v1", "v2"):
        print(f"\n=== Eksperyment LLM ({MODEL_NAME}) — prompt {version} ===")
        y_pred = predict_llm(
            eval_df,
            id_to_info=id_to_info,
            model_name=MODEL_NAME,
            prompt_version=version,
        )

        acc = accuracy(y_true, y_pred)
        mrr = mrr_at_1(y_true, y_pred)
        cov = coverage(y_true, y_pred)

        out_path = OUTPUT_DIR / f"predictions_{version}.json"
        save_predictions(out_path, eval_df, y_true, y_pred)

        print(f"Accuracy : {acc:.4f}")
        print(f"MRR@1    : {mrr:.4f}")
        print(f"Coverage : {cov:.4f}")
        print(f"Zapisano : {out_path}")

        if USE_WANDB and wandb is not None:
            run = wandb.init(
                project=WANDB_PROJECT,
                name=f"llm-{version}-{MODEL_NAME}",
                config={
                    "model_name": MODEL_NAME,
                    "prompt_version": version,
                    "seed": SEED,
                    "num_samples": len(eval_df),
                },
                reinit=True,
            )
            run.log({"accuracy": acc, "mrr_at_1": mrr, "coverage": cov})
            run.finish()