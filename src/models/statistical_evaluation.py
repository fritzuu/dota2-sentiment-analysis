"""
Statistical Significance Testing, Imbalanced Metrics, & Error Analysis
Evaluates Naive Bayes, Bi-LSTM + Attention, and DistilBERT on the exact same
held-out test split (n = 429, seed = 42):
- McNemar's Test (Exact two-sided binomial p-value + continuity-corrected chi-square)
- Paired Bootstrap Resampling (2,000 resamples, 95% CI on Macro F1 & Delta Macro F1)
- Imbalanced Metrics: Toxic F1, PR-AUC (Average Precision), ROC-AUC, MCC
- DistilBERT Error Analysis (exact False Negatives & False Positives)
"""

from __future__ import annotations

import json
import math
import os
import sys
from typing import Any, Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.bilstm_arch import BiLSTMAttentionClassifier, encode_bilstm_text

SEED = 42
N_BOOTSTRAP = 2000
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "dota2_processed.parquet")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
OUTPUT_JSON = os.path.join(MODELS_DIR, "statistical_tests.json")


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, Any]:
    """Compute discordant counts (n10, n01), continuity-corrected chi2, and exact two-sided p-value."""
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    n10 = int(np.sum(correct_a & ~correct_b))
    n01 = int(np.sum(~correct_a & correct_b))
    total = n10 + n01

    if total == 0:
        return {"n10": 0, "n01": 0, "chi2": 0.0, "p_exact": 1.0, "significant_005": False}

    chi2 = ((abs(n10 - n01) - 1.0) ** 2) / total if abs(n10 - n01) >= 1 else 0.0
    k = min(n10, n01)
    tail_prob = sum(math.comb(total, i) for i in range(0, k + 1)) * (0.5 ** total)
    p_exact = min(1.0, 2.0 * tail_prob)
    return {
        "n10": n10,
        "n01": n01,
        "chi2": round(float(chi2), 4),
        "p_exact": round(float(p_exact), 4),
        "significant_005": bool(p_exact < 0.05),
    }


def paired_bootstrap_macro_f1(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Compute paired bootstrap Macro F1 difference, 95% CI, and two-sided p-value."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        f1_a = f1_score(y_true[idx], pred_a[idx], average="macro", zero_division=0)
        f1_b = f1_score(y_true[idx], pred_b[idx], average="macro", zero_division=0)
        diffs[b] = f1_a - f1_b

    mean_diff = float(np.mean(diffs))
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    p_two_sided = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return {
        "delta_macro_f1": round(mean_diff, 4),
        "ci_95": [round(float(ci_low), 4), round(float(ci_high), 4)],
        "p_bootstrap": round(min(1.0, p_two_sided), 4),
    }


def bootstrap_model_ci(y_true: np.ndarray, pred: np.ndarray, n_boot: int = N_BOOTSTRAP, seed: int = SEED) -> List[float]:
    """Compute 95% bootstrap confidence interval for a single model's Macro F1."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        scores[b] = f1_score(y_true[idx], pred[idx], average="macro", zero_division=0)
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def load_test_predictions() -> Tuple[pd.DataFrame, np.ndarray, Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """Load held-out test split (n = 429, seed = 42) and run all 3 saved models."""
    df = pd.read_parquet(DATA_PATH)
    _, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=SEED,
        stratify=df["toxicity_label"],
    )
    texts = test_df["clean_text"].astype(str).tolist()
    y_test = test_df["toxicity_label"].to_numpy(dtype=int)
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))

    # 1. Naive Bayes
    nb = joblib.load(os.path.join(MODELS_DIR, "naive_bayes_model.joblib"))
    vec = joblib.load(os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib"))
    prob_nb = nb.predict_proba(vec.transform(texts))[:, 1]
    pred_nb = (prob_nb >= 0.5).astype(int)

    # 2. Bi-LSTM + Attention
    with open(os.path.join(MODELS_DIR, "bilstm_vocab.json"), "r", encoding="utf-8") as f:
        vocab = json.load(f)
    bilstm = BiLSTMAttentionClassifier(vocab_size=len(vocab), embed_dim=64, hidden_dim=64, num_classes=2).to(device)
    bilstm.load_state_dict(
        torch.load(os.path.join(MODELS_DIR, "bilstm_attention_model.pt"), map_location=device, weights_only=True)
    )
    bilstm.eval()
    encoded = torch.tensor([encode_bilstm_text(t, vocab) for t in texts], dtype=torch.long, device=device)
    with torch.no_grad():
        prob_bi = torch.softmax(bilstm(encoded), dim=1)[:, 1].cpu().numpy()
    pred_bi = (prob_bi >= 0.5).astype(int)

    # 3. DistilBERT
    bert_dir = os.path.join(MODELS_DIR, "distilbert_saved")
    tok = AutoTokenizer.from_pretrained(bert_dir)
    bert = AutoModelForSequenceClassification.from_pretrained(bert_dir).to(device)
    bert.eval()
    enc = tok(texts, truncation=True, padding=True, max_length=128, return_tensors="pt").to(device)
    with torch.no_grad():
        prob_db = torch.softmax(bert(**enc).logits, dim=1)[:, 1].cpu().numpy()
    pred_db = (prob_db >= 0.5).astype(int)

    preds = {
        "naive_bayes": (prob_nb, pred_nb),
        "bilstm": (prob_bi, pred_bi),
        "distilbert": (prob_db, pred_db),
    }
    return test_df.reset_index(drop=True), y_test, preds


def run_statistical_evaluation(output_json: str = OUTPUT_JSON) -> Dict[str, Any]:
    """Run all statistical significance tests, imbalanced metrics, and DistilBERT error analysis."""
    test_df, y_test, preds = load_test_predictions()

    imbalanced_metrics: Dict[str, Any] = {}
    for name, (prob, pred) in preds.items():
        imbalanced_metrics[name] = {
            "toxic_f1": round(float(f1_score(y_test, pred, pos_label=1, zero_division=0)), 4),
            "macro_f1": round(float(f1_score(y_test, pred, average="macro", zero_division=0)), 4),
            "macro_f1_ci_95": bootstrap_model_ci(y_test, pred),
            "pr_auc": round(float(average_precision_score(y_test, prob)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, prob)), 4),
            "mcc": round(float(matthews_corrcoef(y_test, pred)), 4),
        }

    pairs = [
        ("distilbert_vs_naive_bayes", "distilbert", "naive_bayes"),
        ("distilbert_vs_bilstm", "distilbert", "bilstm"),
        ("bilstm_vs_naive_bayes", "bilstm", "naive_bayes"),
    ]
    pairwise_tests: Dict[str, Any] = {}
    for key, a, b in pairs:
        pairwise_tests[key] = {
            "mcnemar": mcnemar_test(y_test, preds[a][1], preds[b][1]),
            "paired_bootstrap": paired_bootstrap_macro_f1(y_test, preds[a][1], preds[b][1]),
        }

    # DistilBERT error analysis (FN & FP)
    db_prob, db_pred = preds["distilbert"]
    fn_mask = (y_test == 1) & (db_pred == 0)
    fp_mask = (y_test == 0) & (db_pred == 1)

    def _collect_cases(mask: np.ndarray) -> List[Dict[str, Any]]:
        cases: List[Dict[str, Any]] = []
        for idx in np.where(mask)[0]:
            row = test_df.iloc[int(idx)]
            cases.append(
                {
                    "recommendation_id": str(row.get("recommendation_id", "")),
                    "language": str(row.get("language", "")),
                    "prob_toxic": round(float(db_prob[int(idx)]), 4),
                    "text": str(row.get("clean_text", ""))[:220],
                }
            )
        return cases

    report = {
        "test_size": int(len(y_test)),
        "toxic_support": int(np.sum(y_test == 1)),
        "civil_support": int(np.sum(y_test == 0)),
        "seed": SEED,
        "bootstrap_resamples": N_BOOTSTRAP,
        "imbalanced_metrics": imbalanced_metrics,
        "pairwise_tests": pairwise_tests,
        "distilbert_error_analysis": {
            "false_negative_count": int(np.sum(fn_mask)),
            "false_positive_count": int(np.sum(fp_mask)),
            "false_negatives": _collect_cases(fn_mask),
            "false_positives": _collect_cases(fp_mask),
        },
    }

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Saved statistical evaluation report to {output_json}")
    return report


if __name__ == "__main__":
    result = run_statistical_evaluation()
    print(json.dumps(result["imbalanced_metrics"], indent=2))
    print(json.dumps(result["pairwise_tests"], indent=2))
