"""
Gold-Standard Human Annotation Exporter & Evaluation Script.
1. --export: Samples a stratified blind subset from the held-out test split for manual team labeling.
2. --evaluate: Computes inter-annotator agreement (Cohen's Kappa) and evaluates Naive Bayes,
   Bi-LSTM, DistilBERT, and Ensemble against human ground-truth labels.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.bilstm_arch import BiLSTMAttentionClassifier, encode_bilstm_text

DEFAULT_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "dota2_processed.parquet")
DEFAULT_TEMPLATE_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "gold_annotation_template_250.csv")
DEFAULT_MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
DEFAULT_GOLD_OUT = os.path.join(DEFAULT_MODELS_DIR, "gold_evaluation_results.json")


def export_blind_sample(data_path: str, output_csv: str, sample_size: int = 250, seed: int = 42) -> str:
    """Export stratified blind samples from the 20% test split for manual human annotation."""
    df = pd.read_parquet(data_path)
    _, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=seed,
        stratify=df["toxicity_label"],
    )
    actual_size = min(sample_size, len(test_df))
    if actual_size < len(test_df):
        sampled_df, _ = train_test_split(
            test_df,
            train_size=actual_size,
            random_state=seed,
            stratify=test_df["toxicity_label"],
        )
    else:
        sampled_df = test_df

    export_df = pd.DataFrame(
        {
            "recommendation_id": sampled_df["recommendation_id"].astype(str),
            "language": sampled_df["language"].astype(str),
            "playtime_forever_hours": sampled_df["playtime_forever_hours"],
            "voted_up": sampled_df["voted_up"],
            "clean_text": sampled_df["clean_text"].astype(str),
            "human_annotator_1": "",
            "human_annotator_2": "",
            "human_final_toxicity": "",
        }
    )
    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    export_df.to_csv(output_csv, index=False)
    print(f"Exported {len(export_df)} blind test samples to {output_csv}")
    return output_csv


def _score_predictions(name: str, y_true: List[int], y_pred: List[int]) -> Dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {
        "model_name": name,
        "accuracy": round(acc, 4),
        "macro_precision": round(float(prec), 4),
        "macro_recall": round(float(rec), 4),
        "macro_f1": round(float(f1), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def evaluate_against_gold(csv_path: str, models_dir: str, output_json: str) -> Dict[str, Any]:
    """Evaluate trained models and inter-annotator agreement against human-labeled CSV."""
    df = pd.read_csv(csv_path)
    labeled = df[df["human_final_toxicity"].isin([0, 1, "0", "1"])].copy()
    if labeled.empty:
        raise ValueError("No valid 0/1 labels found in 'human_final_toxicity' column.")

    texts = labeled["clean_text"].astype(str).tolist()
    y_true = labeled["human_final_toxicity"].astype(int).tolist()

    kappa_val = None
    both = df[
        df["human_annotator_1"].isin([0, 1, "0", "1"]) & df["human_annotator_2"].isin([0, 1, "0", "1"])
    ]
    if not both.empty:
        kappa_val = round(
            float(
                cohen_kappa_score(
                    both["human_annotator_1"].astype(int),
                    both["human_annotator_2"].astype(int),
                )
            ),
            4,
        )

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    results: Dict[str, Any] = {
        "evaluated_samples": len(y_true),
        "cohen_kappa": kappa_val,
        "models": {},
    }
    prob_matrix: List[List[float]] = []

    nb_path = os.path.join(models_dir, "naive_bayes_model.joblib")
    vec_path = os.path.join(models_dir, "tfidf_vectorizer.joblib")
    if os.path.exists(nb_path) and os.path.exists(vec_path):
        nb = joblib.load(nb_path)
        vec = joblib.load(vec_path)
        nb_probs = nb.predict_proba(vec.transform(texts))[:, 1].tolist()
        prob_matrix.append(nb_probs)
        results["models"]["naive_bayes"] = _score_predictions(
            "Multinomial Naive Bayes", y_true, [1 if p >= 0.5 else 0 for p in nb_probs]
        )

    bilstm_path = os.path.join(models_dir, "bilstm_attention_model.pt")
    vocab_path = os.path.join(models_dir, "bilstm_vocab.json")
    if os.path.exists(bilstm_path) and os.path.exists(vocab_path):
        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab = json.load(f)
        bilstm = BiLSTMAttentionClassifier(vocab_size=len(vocab), embed_dim=64, hidden_dim=64, num_classes=2).to(device)
        bilstm.load_state_dict(torch.load(bilstm_path, map_location=device, weights_only=True))
        bilstm.eval()
        encoded = torch.tensor([encode_bilstm_text(t, vocab) for t in texts], dtype=torch.long, device=device)
        with torch.no_grad():
            bilstm_probs = torch.softmax(bilstm(encoded), dim=1)[:, 1].cpu().tolist()
        prob_matrix.append(bilstm_probs)
        results["models"]["bilstm"] = _score_predictions(
            "Bi-LSTM + Attention", y_true, [1 if p >= 0.5 else 0 for p in bilstm_probs]
        )

    bert_dir = os.path.join(models_dir, "distilbert_saved")
    if os.path.exists(os.path.join(bert_dir, "model.safetensors")):
        tok = AutoTokenizer.from_pretrained(bert_dir)
        bert = AutoModelForSequenceClassification.from_pretrained(bert_dir).to(device)
        bert.eval()
        enc = tok(texts, truncation=True, padding=True, max_length=128, return_tensors="pt").to(device)
        with torch.no_grad():
            bert_probs = torch.softmax(bert(**enc).logits, dim=1)[:, 1].cpu().tolist()
        prob_matrix.append(bert_probs)
        results["models"]["distilbert"] = _score_predictions(
            "DistilBERT", y_true, [1 if p >= 0.5 else 0 for p in bert_probs]
        )

    if len(prob_matrix) > 1:
        avg_probs = [sum(col) / len(col) for col in zip(*prob_matrix)]
        results["models"]["ensemble"] = _score_predictions(
            "Soft-Voting Ensemble", y_true, [1 if p >= 0.5 else 0 for p in avg_probs]
        )

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gold-standard human annotation & evaluation helper.")
    parser.add_argument("--export", action="store_true", help="Export 250 blind test samples for manual annotation.")
    parser.add_argument("--evaluate", type=str, help="Path to human-annotated CSV file to evaluate models.")
    parser.add_argument("--sample-size", type=int, default=250, help="Number of blind samples to export.")
    args = parser.parse_args()

    if args.export:
        export_blind_sample(DEFAULT_DATA_PATH, DEFAULT_TEMPLATE_PATH, sample_size=args.sample_size)
    elif args.evaluate:
        evaluate_against_gold(args.evaluate, DEFAULT_MODELS_DIR, DEFAULT_GOLD_OUT)
    else:
        parser.print_help()
