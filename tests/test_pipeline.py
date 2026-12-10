"""Unit and integration tests for NLP preprocessing, model architecture, and FastAPI endpoints."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
import torch
from fastapi.testclient import TestClient

from src.api.main import app
from src.models.bilstm_arch import BiLSTMAttentionClassifier, encode_bilstm_text
from src.nlp.preprocess import assign_lexicon_labels, clean_review_text, process_raw_reviews


class TestNLPPreprocess(unittest.TestCase):
    def test_clean_review_text_strips_bbcode_and_urls(self) -> None:
        raw = "[b]Great game[/b] check https://example.com ═══ ok"
        self.assertEqual(clean_review_text(raw), "Great game check ok")

    def test_negation_is_not_flagged_as_toxic(self) -> None:
        tox, beg, sentiment, kws = assign_lexicon_labels(
            "Actually not toxic at all, very friendly and fun game.",
            voted_up=True,
            playtime_hours=120.0,
        )
        self.assertEqual(tox, 0)
        self.assertEqual(beg, 0)
        self.assertEqual(sentiment, "positive")
        self.assertEqual(kws, [])

    def test_word_boundary_avoids_substring_false_positive(self) -> None:
        tox, _, _, kws = assign_lexicon_labels(
            "Whatever happens, I enjoy the strategy and teamwork.",
            voted_up=True,
            playtime_hours=50.0,
        )
        self.assertEqual(tox, 0)
        self.assertNotIn("hate", kws)

    def test_toxic_positive_divergence_detected(self) -> None:
        tox, beg, sentiment, kws = assign_lexicon_labels(
            "Best strategy game, but community is toxic and full of smurf griefers.",
            voted_up=True,
            playtime_hours=500.0,
        )
        self.assertEqual(tox, 1)
        self.assertEqual(beg, -1)
        self.assertEqual(sentiment, "toxic_positive")
        self.assertIn("toxic", kws)

    def test_process_raw_reviews_filters_unsupported_languages(self) -> None:
        sample = [
            {
                "recommendation_id": "1",
                "language": "english",
                "review_text": "Great game and very fun with friends.",
                "voted_up": True,
                "playtime_forever_hours": 100.0,
            },
            {
                "recommendation_id": "2",
                "language": "russian",
                "review_text": "Отличная игра, но много токсичных игроков.",
                "voted_up": True,
                "playtime_forever_hours": 200.0,
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_path = os.path.join(tmpdir, "raw.json")
            out_parquet = os.path.join(tmpdir, "out.parquet")
            with open(raw_path, "w", encoding="utf-8") as f:
                json.dump(sample, f)
            df = process_raw_reviews(raw_path, out_parquet)
            self.assertEqual(len(df), 1)
            self.assertEqual(df.iloc[0]["language"], "english")


class TestBiLSTMArch(unittest.TestCase):
    def test_encode_and_forward_shape(self) -> None:
        vocab = {"<pad>": 0, "<unk>": 1, "toxic": 2, "game": 3}
        encoded = encode_bilstm_text("toxic game", vocab, max_len=16)
        self.assertEqual(len(encoded), 16)
        model = BiLSTMAttentionClassifier(vocab_size=len(vocab), embed_dim=16, hidden_dim=16, num_classes=2)
        logits = model(torch.tensor([encoded], dtype=torch.long))
        self.assertEqual(tuple(logits.shape), (1, 2))


class TestFastAPIEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client.__exit__(None, None, None)

    def test_healthz(self) -> None:
        res = self.client.get("/healthz")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "ok")

    def test_overview_and_reviews(self) -> None:
        ov = self.client.get("/api/v1/dota2/overview")
        self.assertEqual(ov.status_code, 200)
        body = ov.json()
        self.assertGreater(body["total_reviews_analyzed"], 0)
        self.assertGreaterEqual(body["community_toxicity_index"], 0.0)
        self.assertLessEqual(body["community_toxicity_index"], 100.0)

        revs = self.client.get("/api/v1/dota2/reviews?page=1&page_size=5")
        self.assertEqual(revs.status_code, 200)
        self.assertEqual(len(revs.json()["reviews"]), 5)

    def test_predict_all_engines(self) -> None:
        for engine in ("naive_bayes", "bilstm", "distilbert", "ensemble"):
            res = self.client.post(
                "/api/v1/predict",
                json={"text": "Very toxic teammates and smurfs ruining beginner games.", "model_type": engine},
            )
            self.assertEqual(res.status_code, 200)
            payload = res.json()
            self.assertEqual(payload["model_used"], engine)
            self.assertIn("is_toxic", payload)
            self.assertGreaterEqual(payload["toxicity_confidence"], 0.0)
            self.assertLessEqual(payload["toxicity_confidence"], 1.0)


if __name__ == "__main__":
    unittest.main()
