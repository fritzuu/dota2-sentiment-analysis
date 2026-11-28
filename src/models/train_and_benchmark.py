"""
Model Training & Benchmarking Pipeline:
1. Multinomial Naive Bayes (Baseline TF-IDF)
2. Bidirectional LSTM with Attention (PyTorch Deep Learning)
3. DistilBERT Sequence Classifier (Hugging Face Transformer)
Evaluates Accuracy, Precision, Recall, F1-Score, Latency, and saves artifacts.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ModelBenchmark")

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
logger.info("Using compute device: %s", DEVICE)


# -------------------------------------------------------------
# Bi-LSTM Architecture with Attention Mechanism
# -------------------------------------------------------------
class Attention(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, rnn_outputs: torch.Tensor) -> torch.Tensor:
        # rnn_outputs: (batch_size, seq_len, hidden_dim)
        weights = torch.softmax(self.attn(rnn_outputs), dim=1)  # (batch_size, seq_len, 1)
        context = torch.sum(weights * rnn_outputs, dim=1)  # (batch_size, hidden_dim)
        return context


class BiLSTMAttentionClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 100, hidden_dim: int = 128, num_classes: int = 2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim // 2,
            batch_first=True,
            bidirectional=True,
            num_layers=1,
            dropout=0.0,
        )
        self.attention = Attention(hidden_dim)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded)
        context = self.attention(lstm_out)
        out = self.fc(self.dropout(context))
        return out


class TextSequenceDataset(Dataset):
    def __init__(self, sequences: List[List[int]], labels: List[int], max_len: int = 120):
        self.sequences = sequences
        self.labels = labels
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        seq = self.sequences[idx][: self.max_len]
        padded = seq + [0] * (self.max_len - len(seq))
        return torch.tensor(padded, dtype=torch.long), torch.tensor(self.labels[idx], dtype=torch.long)


# -------------------------------------------------------------
# Main Trainer & Benchmarker
# -------------------------------------------------------------
class BenchmarkPipeline:
    def __init__(self, data_path: str, output_dir: str):
        self.data_path = data_path
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        logger.info("Loading processed dataset from %s", self.data_path)
        self.df = pd.read_parquet(self.data_path)

        # We focus on toxicity classification (0: Civil, 1: Toxic)
        self.texts = self.df["clean_text"].tolist()
        self.labels = self.df["toxicity_label"].tolist()

        # Stratified Train-Test Split (80% Train, 20% Test)
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.texts, self.labels, test_size=0.2, random_state=42, stratify=self.labels
        )
        logger.info("Split dataset: Train=%d, Test=%d", len(self.X_train), len(self.X_test))

        self.results: Dict[str, Any] = {}

    def run_naive_bayes(self) -> Dict[str, Any]:
        logger.info(">>> Training Model 1: Multinomial Naive Bayes (Baseline)")
        start_time = time.time()

        vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=6000, sublinear_tf=True)
        X_train_vec = vectorizer.fit_transform(self.X_train)
        X_test_vec = vectorizer.transform(self.X_test)

        nb_model = MultinomialNB(alpha=0.3)
        nb_model.fit(X_train_vec, self.y_train)
        train_time = round(time.time() - start_time, 4)

        # Inference speed test
        inf_start = time.time()
        y_pred = nb_model.predict(X_test_vec)
        inf_time_ms = round(((time.time() - inf_start) / len(self.X_test)) * 1000, 3)

        acc = float(accuracy_score(self.y_test, y_pred))
        prec, rec, f1, _ = precision_recall_fscore_support(self.y_test, y_pred, average="macro", zero_division=0)
        cm = confusion_matrix(self.y_test, y_pred).tolist()

        # Save artifacts
        model_save_path = os.path.join(self.output_dir, "naive_bayes_model.joblib")
        vec_save_path = os.path.join(self.output_dir, "tfidf_vectorizer.joblib")
        joblib.dump(nb_model, model_save_path)
        joblib.dump(vectorizer, vec_save_path)

        metrics = {
            "model_name": "Multinomial Naive Bayes",
            "model_type": "Statistical Baseline (TF-IDF)",
            "accuracy": round(acc, 4),
            "macro_precision": round(float(prec), 4),
            "macro_recall": round(float(rec), 4),
            "macro_f1": round(float(f1), 4),
            "confusion_matrix": cm,
            "training_time_sec": train_time,
            "latency_ms_per_sample": inf_time_ms,
            "model_size_mb": round(os.path.getsize(model_save_path) / (1024 * 1024), 3),
        }
        logger.info("Naive Bayes Result: F1=%.4f, Acc=%.4f, Latency=%.2f ms", f1, acc, inf_time_ms)
        self.results["naive_bayes"] = metrics
        return metrics

    def run_bilstm(self) -> Dict[str, Any]:
        logger.info(">>> Training Model 2: Bi-LSTM with Attention (Deep Learning)")
        start_time = time.time()

        # Build vocabulary
        vocab = {"<pad>": 0, "<unk>": 1}
        for text in self.X_train:
            for word in text.lower().split():
                if word not in vocab:
                    vocab[word] = len(vocab)

        def text_to_seq(t: str) -> List[int]:
            return [vocab.get(w, 1) for w in t.lower().split()]

        train_seqs = [text_to_seq(t) for t in self.X_train]
        test_seqs = [text_to_seq(t) for t in self.X_test]

        train_dataset = TextSequenceDataset(train_seqs, self.y_train)
        test_dataset = TextSequenceDataset(test_seqs, self.y_test)

        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

        model = BiLSTMAttentionClassifier(vocab_size=len(vocab), embed_dim=64, hidden_dim=64, num_classes=2).to(DEVICE)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4)

        # Train loop (5 epochs)
        model.train()
        for epoch in range(6):
            for seqs, labels in train_loader:
                seqs, labels = seqs.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()
                outputs = model(seqs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

        train_time = round(time.time() - start_time, 4)

        # Inference & Evaluation
        model.eval()
        all_preds = []
        inf_start = time.time()
        with torch.no_grad():
            for seqs, _ in test_loader:
                seqs = seqs.to(DEVICE)
                preds = model(seqs).argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
        inf_time_ms = round(((time.time() - inf_start) / len(self.X_test)) * 1000, 3)

        acc = float(accuracy_score(self.y_test, all_preds))
        prec, rec, f1, _ = precision_recall_fscore_support(self.y_test, all_preds, average="macro", zero_division=0)
        cm = confusion_matrix(self.y_test, all_preds).tolist()

        model_save_path = os.path.join(self.output_dir, "bilstm_attention_model.pt")
        vocab_save_path = os.path.join(self.output_dir, "bilstm_vocab.json")
        torch.save(model.state_dict(), model_save_path)
        with open(vocab_save_path, "w", encoding="utf-8") as f:
            json.dump(vocab, f)

        metrics = {
            "model_name": "Bi-LSTM + Attention",
            "model_type": "Deep Recurrent Sequence Network",
            "accuracy": round(acc, 4),
            "macro_precision": round(float(prec), 4),
            "macro_recall": round(float(rec), 4),
            "macro_f1": round(float(f1), 4),
            "confusion_matrix": cm,
            "training_time_sec": train_time,
            "latency_ms_per_sample": inf_time_ms,
            "model_size_mb": round(os.path.getsize(model_save_path) / (1024 * 1024), 3),
        }
        logger.info("Bi-LSTM Result: F1=%.4f, Acc=%.4f, Latency=%.2f ms", f1, acc, inf_time_ms)
        self.results["bilstm"] = metrics
        return metrics

    def run_distilbert(self) -> Dict[str, Any]:
        logger.info(">>> Training Model 3: DistilBERT (Transformer - SOTA)")
        start_time = time.time()
        checkpoint = "distilbert-base-uncased"

        tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=2).to(DEVICE)

        train_encodings = tokenizer(self.X_train, truncation=True, padding=True, max_length=128, return_tensors="pt")
        test_encodings = tokenizer(self.X_test, truncation=True, padding=True, max_length=128, return_tensors="pt")

        class HuggingFaceDataset(Dataset):
            def __init__(self, encodings: Dict[str, torch.Tensor], labels: List[int]):
                self.encodings = encodings
                self.labels = labels

            def __len__(self) -> int:
                return len(self.labels)

            def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
                item = {k: v[idx] for k, v in self.encodings.items()}
                item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
                return item

        train_dataset = HuggingFaceDataset(train_encodings, self.y_train)
        test_dataset = HuggingFaceDataset(test_encodings, self.y_test)

        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

        # Fine-tune 2 epochs for optimal CPU/MPS speed & convergence
        model.train()
        for epoch in range(2):
            for batch in train_loader:
                optimizer.zero_grad()
                input_ids = batch["input_ids"].to(DEVICE)
                attention_mask = batch["attention_mask"].to(DEVICE)
                labels = batch["labels"].to(DEVICE)

                outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss
                loss.backward()
                optimizer.step()

        train_time = round(time.time() - start_time, 4)

        # Inference test
        model.eval()
        all_preds = []
        inf_start = time.time()
        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch["input_ids"].to(DEVICE)
                attention_mask = batch["attention_mask"].to(DEVICE)
                logits = model(input_ids, attention_mask=attention_mask).logits
                preds = logits.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
        inf_time_ms = round(((time.time() - inf_start) / len(self.X_test)) * 1000, 3)

        acc = float(accuracy_score(self.y_test, all_preds))
        prec, rec, f1, _ = precision_recall_fscore_support(self.y_test, all_preds, average="macro", zero_division=0)
        cm = confusion_matrix(self.y_test, all_preds).tolist()

        save_dir = os.path.join(self.output_dir, "distilbert_saved")
        os.makedirs(save_dir, exist_ok=True)
        model.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)

        # Calculate directory size
        total_size = sum(
            os.path.getsize(os.path.join(save_dir, f)) for f in os.listdir(save_dir) if os.path.isfile(os.path.join(save_dir, f))
        )

        metrics = {
            "model_name": "DistilBERT",
            "model_type": "Pretrained Transformer (Fine-tuned)",
            "accuracy": round(acc, 4),
            "macro_precision": round(float(prec), 4),
            "macro_recall": round(float(rec), 4),
            "macro_f1": round(float(f1), 4),
            "confusion_matrix": cm,
            "training_time_sec": train_time,
            "latency_ms_per_sample": inf_time_ms,
            "model_size_mb": round(total_size / (1024 * 1024), 2),
        }
        logger.info("DistilBERT Result: F1=%.4f, Acc=%.4f, Latency=%.2f ms", f1, acc, inf_time_ms)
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
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_file = os.path.join(base_dir, "data", "processed", "dota2_processed.parquet")
    models_dir = os.path.join(base_dir, "models")
    pipeline = BenchmarkPipeline(data_path=data_file, output_dir=models_dir)
    pipeline.run_all_and_save()
