"""
Model Training & Benchmarking Pipeline:
1. Multinomial Naive Bayes (Baseline TF-IDF)
2. Bidirectional LSTM with Attention (PyTorch Deep Learning, Class-Weighted + Val Early Selection)
3. DistilBERT Sequence Classifier (Hugging Face Transformer, Class-Weighted + Val Early Selection)
Evaluates Accuracy, Precision, Recall, F1-Score, Latency, and saves artifacts.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import random
import sys
import time
from typing import Any, Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.utils.class_weight import compute_class_weight
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Ensure project root is importable when invoked as `python3 src/models/train_and_benchmark.py`
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.bilstm_arch import BiLSTMAttentionClassifier, encode_bilstm_text

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ModelBenchmark")

SEED = 42
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))


def set_reproducible_seed(seed: int = SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TextSequenceDataset(Dataset):
    """PyTorch Dataset wrapping pre-encoded integer token sequences."""

    def __init__(self, sequences: List[List[int]], labels: List[int]):
        self.sequences = sequences
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.sequences[idx], dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


class HuggingFaceDataset(Dataset):
    """PyTorch Dataset wrapping tokenized Hugging Face inputs and labels."""

    def __init__(self, encodings: Dict[str, torch.Tensor], labels: List[int]):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def compute_classification_metrics(y_true: List[int], y_pred: List[int]) -> Tuple[float, float, float, float, List[List[int]]]:
    """Compute accuracy, macro precision/recall/F1, and confusion matrix."""
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()
    return acc, float(prec), float(rec), float(f1), cm


class BenchmarkPipeline:
    """Trains, validates, and benchmarks Naive Bayes, Bi-LSTM + Attention, and DistilBERT."""

    def __init__(self, data_path: str, output_dir: str, seed: int = SEED):
        set_reproducible_seed(seed)
        self.seed = seed
        self.data_path = data_path
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        logger.info("Using compute device: %s | Seed: %d", DEVICE, self.seed)
        logger.info("Loading processed dataset from %s", self.data_path)
        self.df = pd.read_parquet(self.data_path)

        texts = self.df["clean_text"].tolist()
        labels = self.df["toxicity_label"].tolist()

        # Stratified Hold-out Split: 80% Train+Val, 20% Held-out Test
        X_train_full, self.X_test, y_train_full, self.y_test = train_test_split(
            texts, labels, test_size=0.2, random_state=self.seed, stratify=labels
        )
        # Stratified Validation Split from Training Pool: 85% Train (~68% total), 15% Val (~12% total)
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_train_full, y_train_full, test_size=0.15, random_state=self.seed, stratify=y_train_full
        )
        self.X_train_full = X_train_full
        self.y_train_full = y_train_full

        weights = compute_class_weight(
            class_weight="balanced",
            classes=np.array([0, 1]),
            y=np.array(self.y_train),
        )
        self.class_weights = torch.tensor(weights, dtype=torch.float32, device=DEVICE)
        logger.info(
            "Dataset split -> Train=%d, Val=%d, Test=%d | Class weights=%s",
            len(self.X_train),
            len(self.X_val),
            len(self.X_test),
            [round(float(w), 3) for w in weights],
        )

        self.results: Dict[str, Any] = {}

    def run_naive_bayes(self) -> Dict[str, Any]:
        logger.info(">>> Training Model 1: Multinomial Naive Bayes (Baseline)")
        start_time = time.time()

        vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=6000, sublinear_tf=True)
        X_train_vec = vectorizer.fit_transform(self.X_train_full)
        X_test_vec = vectorizer.transform(self.X_test)

        nb_model = MultinomialNB(alpha=0.3)
        nb_model.fit(X_train_vec, self.y_train_full)
        train_time = round(time.time() - start_time, 4)

        inf_start = time.time()
        y_pred = nb_model.predict(X_test_vec)
        inf_time_ms = round(((time.time() - inf_start) / len(self.X_test)) * 1000, 3)

        acc, prec, rec, f1, cm = compute_classification_metrics(self.y_test, y_pred.tolist())

        model_save_path = os.path.join(self.output_dir, "naive_bayes_model.joblib")
        vec_save_path = os.path.join(self.output_dir, "tfidf_vectorizer.joblib")
        joblib.dump(nb_model, model_save_path)
        joblib.dump(vectorizer, vec_save_path)

        metrics = {
            "model_name": "Multinomial Naive Bayes",
            "model_type": "Statistical Baseline (TF-IDF)",
            "accuracy": round(acc, 4),
            "macro_precision": round(prec, 4),
            "macro_recall": round(rec, 4),
            "macro_f1": round(f1, 4),
            "confusion_matrix": cm,
            "training_time_sec": train_time,
            "latency_ms_per_sample": inf_time_ms,
            "model_size_mb": round(os.path.getsize(model_save_path) / (1024 * 1024), 3),
        }
        logger.info("Naive Bayes Result: F1=%.4f, Acc=%.4f, Latency=%.3f ms", f1, acc, inf_time_ms)
        self.results["naive_bayes"] = metrics
        return metrics

    def run_bilstm(self, max_epochs: int = 10) -> Dict[str, Any]:
        logger.info(">>> Training Model 2: Bi-LSTM with Attention (Class-Weighted + Val Checkpointing)")
        start_time = time.time()

        vocab: Dict[str, int] = {"<pad>": 0, "<unk>": 1}
        for text in self.X_train:
            for word in text.lower().split():
                if word not in vocab:
                    vocab[word] = len(vocab)

        train_dataset = TextSequenceDataset([encode_bilstm_text(t, vocab) for t in self.X_train], self.y_train)
        val_dataset = TextSequenceDataset([encode_bilstm_text(t, vocab) for t in self.X_val], self.y_val)
        test_dataset = TextSequenceDataset([encode_bilstm_text(t, vocab) for t in self.X_test], self.y_test)

        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

        model = BiLSTMAttentionClassifier(vocab_size=len(vocab), embed_dim=64, hidden_dim=64, num_classes=2).to(DEVICE)
        criterion = nn.CrossEntropyLoss(weight=self.class_weights)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4)

        best_val_f1 = -1.0
        best_state = copy.deepcopy(model.state_dict())

        for epoch in range(max_epochs):
            model.train()
            for seqs, labels in train_loader:
                seqs, labels = seqs.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()
                outputs = model(seqs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

            model.eval()
            val_preds: List[int] = []
            with torch.no_grad():
                for seqs, _ in val_loader:
                    preds = model(seqs.to(DEVICE)).argmax(dim=1).cpu().tolist()
                    val_preds.extend(preds)
            _, _, _, val_f1, _ = compute_classification_metrics(self.y_val, val_preds)
            logger.info("Bi-LSTM Epoch %d/%d | Val Macro F1=%.4f", epoch + 1, max_epochs, val_f1)
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_state = copy.deepcopy(model.state_dict())

        model.load_state_dict(best_state)
        train_time = round(time.time() - start_time, 4)

        model.eval()
        all_preds: List[int] = []
        inf_start = time.time()
        with torch.no_grad():
            for seqs, _ in test_loader:
                preds = model(seqs.to(DEVICE)).argmax(dim=1).cpu().tolist()
                all_preds.extend(preds)
        inf_time_ms = round(((time.time() - inf_start) / len(self.X_test)) * 1000, 3)

        acc, prec, rec, f1, cm = compute_classification_metrics(self.y_test, all_preds)

        model_save_path = os.path.join(self.output_dir, "bilstm_attention_model.pt")
        vocab_save_path = os.path.join(self.output_dir, "bilstm_vocab.json")
        torch.save(model.state_dict(), model_save_path)
        with open(vocab_save_path, "w", encoding="utf-8") as f:
            json.dump(vocab, f)

        metrics = {
            "model_name": "Bi-LSTM + Attention",
            "model_type": "Deep Recurrent Sequence Network",
            "accuracy": round(acc, 4),
            "macro_precision": round(prec, 4),
            "macro_recall": round(rec, 4),
            "macro_f1": round(f1, 4),
            "confusion_matrix": cm,
            "training_time_sec": train_time,
            "latency_ms_per_sample": inf_time_ms,
            "model_size_mb": round(os.path.getsize(model_save_path) / (1024 * 1024), 3),
        }
        logger.info("Bi-LSTM Result (Best Val F1=%.4f): Test F1=%.4f, Acc=%.4f, Latency=%.3f ms", best_val_f1, f1, acc, inf_time_ms)
        self.results["bilstm"] = metrics
        return metrics

    def run_distilbert(self, max_epochs: int = 3) -> Dict[str, Any]:
        logger.info(">>> Training Model 3: DistilBERT (Class-Weighted + Val Checkpointing)")
        start_time = time.time()
        checkpoint = "distilbert-base-uncased"

        tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=2).to(DEVICE)

        train_encodings = tokenizer(self.X_train, truncation=True, padding=True, max_length=128, return_tensors="pt")
        val_encodings = tokenizer(self.X_val, truncation=True, padding=True, max_length=128, return_tensors="pt")
        test_encodings = tokenizer(self.X_test, truncation=True, padding=True, max_length=128, return_tensors="pt")

        train_loader = DataLoader(HuggingFaceDataset(train_encodings, self.y_train), batch_size=16, shuffle=True)
        val_loader = DataLoader(HuggingFaceDataset(val_encodings, self.y_val), batch_size=16, shuffle=False)
        test_loader = DataLoader(HuggingFaceDataset(test_encodings, self.y_test), batch_size=16, shuffle=False)

        criterion = nn.CrossEntropyLoss(weight=self.class_weights)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

        best_val_f1 = -1.0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        for epoch in range(max_epochs):
            model.train()
            for batch in train_loader:
                optimizer.zero_grad()
                input_ids = batch["input_ids"].to(DEVICE)
                attention_mask = batch["attention_mask"].to(DEVICE)
                labels = batch["labels"].to(DEVICE)

                logits = model(input_ids, attention_mask=attention_mask).logits
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()

            model.eval()
            val_preds: List[int] = []
            with torch.no_grad():
                for batch in val_loader:
                    logits = model(
                        batch["input_ids"].to(DEVICE),
                        attention_mask=batch["attention_mask"].to(DEVICE),
                    ).logits
                    val_preds.extend(logits.argmax(dim=1).cpu().tolist())
            _, _, _, val_f1, _ = compute_classification_metrics(self.y_val, val_preds)
            logger.info("DistilBERT Epoch %d/%d | Val Macro F1=%.4f", epoch + 1, max_epochs, val_f1)
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
        train_time = round(time.time() - start_time, 4)

        model.eval()
        all_preds: List[int] = []
        inf_start = time.time()
        with torch.no_grad():
            for batch in test_loader:
                logits = model(
                    batch["input_ids"].to(DEVICE),
                    attention_mask=batch["attention_mask"].to(DEVICE),
                ).logits
                all_preds.extend(logits.argmax(dim=1).cpu().tolist())
        inf_time_ms = round(((time.time() - inf_start) / len(self.X_test)) * 1000, 3)

        acc, prec, rec, f1, cm = compute_classification_metrics(self.y_test, all_preds)

        save_dir = os.path.join(self.output_dir, "distilbert_saved")
        os.makedirs(save_dir, exist_ok=True)
        model.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)

        total_size = sum(
            os.path.getsize(os.path.join(save_dir, f))
            for f in os.listdir(save_dir)
            if os.path.isfile(os.path.join(save_dir, f))
        )

        metrics = {
            "model_name": "DistilBERT",
            "model_type": "Pretrained Transformer (Fine-tuned)",
            "accuracy": round(acc, 4),
            "macro_precision": round(prec, 4),
            "macro_recall": round(rec, 4),
            "macro_f1": round(f1, 4),
            "confusion_matrix": cm,
            "training_time_sec": train_time,
            "latency_ms_per_sample": inf_time_ms,
            "model_size_mb": round(total_size / (1024 * 1024), 2),
        }
        logger.info("DistilBERT Result (Best Val F1=%.4f): Test F1=%.4f, Acc=%.4f, Latency=%.3f ms", best_val_f1, f1, acc, inf_time_ms)
        self.results["distilbert"] = metrics
        return metrics

    def run_all_and_save(self) -> Dict[str, Any]:
        self.run_naive_bayes()
        self.run_bilstm()
        self.run_distilbert()

        benchmark_file = os.path.join(self.output_dir, "benchmark_results.json")
        with open(benchmark_file, "w", encoding="utf-8") as f:
            json.dump(self.results, f, indent=2)
        logger.info("All models trained and benchmark saved to %s", benchmark_file)
        return self.results


if __name__ == "__main__":
    data_file = os.path.join(PROJECT_ROOT, "data", "processed", "dota2_processed.parquet")
    models_dir = os.path.join(PROJECT_ROOT, "models")
    pipeline = BenchmarkPipeline(data_path=data_file, output_dir=models_dir)
    pipeline.run_all_and_save()
