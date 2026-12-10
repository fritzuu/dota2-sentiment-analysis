"""Shared Bi-LSTM + Attention architecture and inference utilities."""

from __future__ import annotations

from typing import Dict, List
import torch
import torch.nn as nn


class Attention(nn.Module):
    """Additive sequence attention layer over Bi-LSTM hidden states."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, rnn_outputs: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.attn(rnn_outputs), dim=1)
        return torch.sum(weights * rnn_outputs, dim=1)


class BiLSTMAttentionClassifier(nn.Module):
    """Bidirectional LSTM sequence classifier with attention pooling."""

    def __init__(self, vocab_size: int, embed_dim: int = 64, hidden_dim: int = 64, num_classes: int = 2):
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
        return self.fc(self.dropout(context))


def encode_bilstm_text(text: str, vocab: Dict[str, int], max_len: int = 120) -> List[int]:
    """Tokenize and pad/truncate text into Bi-LSTM vocabulary indices."""
    tokens = [vocab.get(w, 1) for w in text.lower().split()][:max_len]
    if len(tokens) < max_len:
        tokens.extend([0] * (max_len - len(tokens)))
    return tokens
