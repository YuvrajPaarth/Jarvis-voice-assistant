#!/usr/bin/env python3
"""Measure real Ollama/Chroma distances and recommend a threshold.

This script is read-only. It does not change Jarvis config or the Chroma index.
"""

import argparse
import json
import math
import os

import chromadb
import requests


OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"
EMBED_MODEL = "nomic-embed-text"
CHROMA_PATH = os.path.expanduser("~/.jarvis/chroma_db")
QUESTIONS_PATH = os.path.join(os.path.dirname(__file__), "calibration_questions.json")


def embed(text: str) -> list[float]:
    response = requests.post(
        OLLAMA_EMBED_URL,
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=30,
    )
    response.raise_for_status()
    value = response.json().get("embedding")
    if not isinstance(value, list) or not value:
        raise RuntimeError("Ollama returned no embedding")
    return value


def load_questions(path: str) -> list[dict]:
    with open(path, "r") as handle:
        data = json.load(handle)
    questions = data.get("questions")
    if not isinstance(questions, list) or len(questions) != 24:
        raise ValueError("calibration set must contain exactly 24 questions")
    return questions


def measure(collection, questions: list[dict], k: int) -> list[dict]:
    rows = []
    for item in questions:
        vector = embed(item["question"])
        result = collection.query(
            query_embeddings=[vector],
            n_results=k,
            include=["metadatas", "distances"],
        )
        distances = result.get("distances", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        if not distances:
            raise RuntimeError(f"no Chroma result for question {item['id']}")
        rows.append({
            **item,
            "best_distance": float(distances[0]),
            "distances": [float(d) for d in distances],
            "sources": [os.path.basename(m.get("source", "unknown"))
                        for m in metadatas if isinstance(m, dict)],
        })
    return rows


def evaluate(rows: list[dict], threshold: float) -> dict:
    tp = tn = fp = fn = 0
    for row in rows:
        predicted = row["best_distance"] <= threshold
        actual = bool(row["answerable"])
        if predicted and actual:
            tp += 1
        elif predicted and not actual:
            fp += 1
        elif not predicted and actual:
            fn += 1
        else:
            tn += 1
    total = len(rows)
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    accuracy = (tp + tn) / total if total else 0.0
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "recall": recall, "specificity": specificity, "accuracy": accuracy}


def choose_threshold(rows: list[dict]) -> float:
    positives = [r["best_distance"] for r in rows if r["answerable"]]
    if not positives:
        raise ValueError("calibration set has no answerable questions")
    # Keep every known answerable question, then round upward to a stable
    # two-decimal config value.
    return math.ceil((max(positives) - 1e-12) * 100) / 100


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default=QUESTIONS_PATH)
    parser.add_argument("--chroma", default=CHROMA_PATH)
    parser.add_argument("--k", type=int, default=4)
    args = parser.parse_args()

    questions = load_questions(args.questions)
    collection = chromadb.PersistentClient(path=args.chroma).get_collection("jarvis_files")
    rows = measure(collection, questions, args.k)
    threshold = choose_threshold(rows)
    metrics = evaluate(rows, threshold)

    for row in rows:
        print(f"{row['id']:02d} best={row['best_distance']:.6f} "
              f"answerable={row['answerable']} sources={'|'.join(row['sources'])}")
    print("\nRecommended threshold: {:.2f}".format(threshold))
    print("Metrics: " + json.dumps(metrics, sort_keys=True))
    print("False positives: " + ", ".join(
        str(r["id"]) for r in rows
        if r["best_distance"] <= threshold and not r["answerable"]))
    print("False negatives: " + ", ".join(
        str(r["id"]) for r in rows
        if r["best_distance"] > threshold and r["answerable"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
