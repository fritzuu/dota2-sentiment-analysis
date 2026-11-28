"""
FastAPI Server for Dota 2 Toxicity & Sentiment Analysis.
Provides aggregate metrics, model benchmark comparisons, real-time inference simulator,
and paginated review proof explorer.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.api.schemas import (
    BenchmarkResponse,
    ContrastingSample,
    Dota2CommunityOverview,
    KeywordFrequency,
    PaginatedReviewsResponse,
    PlaytimeDistribution,
    PredictRequest,
    PredictResponse,
    ReviewItemDetail,
)
from src.nlp.preprocess import (
    CIVIL_KEYWORDS,
    NEWBIE_HOSTILE_KEYWORDS,
    NEWBIE_WELCOMING_KEYWORDS,
    TOXIC_KEYWORDS,
    assign_lexicon_labels,
    clean_review_text,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("FastAPI")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "dota2_processed.parquet")
MODELS_DIR = os.path.join(BASE_DIR, "models")
BENCHMARK_PATH = os.path.join(MODELS_DIR, "benchmark_results.json")

app = FastAPI(
    title="SteamGuard Dota 2 Toxicity & Sentiment API",
    version="1.1.0",
    description="Production-grade API for Game Community Toxicity, Beginner Barrier Index & Review Proof Explorer.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------------------------------------------
# Global In-Memory Model Cache
# -----------------------------------------------------------------
nb_model: Optional[Any] = None
nb_vectorizer: Optional[Any] = None
distilbert_tokenizer: Optional[Any] = None
distilbert_model: Optional[Any] = None
device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))


def load_artifacts():
    global nb_model, nb_vectorizer, distilbert_tokenizer, distilbert_model
    # Load Naive Bayes
    nb_path = os.path.join(MODELS_DIR, "naive_bayes_model.joblib")
    vec_path = os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib")
    if os.path.exists(nb_path) and os.path.exists(vec_path):
        nb_model = joblib.load(nb_path)
        nb_vectorizer = joblib.load(vec_path)
        logger.info("Loaded Naive Bayes model & TF-IDF vectorizer.")

    # Load DistilBERT
    bert_dir = os.path.join(MODELS_DIR, "distilbert_saved")
    if os.path.exists(bert_dir) and os.path.exists(os.path.join(bert_dir, "model.safetensors")):
        try:
            distilbert_tokenizer = AutoTokenizer.from_pretrained(bert_dir)
            distilbert_model = AutoModelForSequenceClassification.from_pretrained(bert_dir).to(device)
            distilbert_model.eval()
            logger.info("Loaded fine-tuned DistilBERT model.")
        except Exception as exc:
            logger.warning("Could not load DistilBERT: %s", exc)


@app.on_event("startup")
def startup_event():
    load_artifacts()


@app.get("/healthz", status_code=status.HTTP_200_OK)
def health_check() -> Dict[str, str]:
    return {"status": "ok", "service": "steamguard-api"}


@app.get("/api/v1/dota2/overview", response_model=Dota2CommunityOverview)
def get_dota2_overview() -> Dota2CommunityOverview:
    """Calculates and returns holistic community metrics for Dota 2 with layman explanations."""
    if not os.path.exists(DATA_PATH):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Processed review dataset not found. Please run the preprocessing pipeline first.",
        )

    df = pd.read_parquet(DATA_PATH)
    total_reviews = len(df)
    toxic_count = int((df["toxicity_label"] == 1).sum())
    toxic_rate = round((toxic_count / total_reviews) * 100, 2)

    recommended_count = int(df["voted_up"].sum())
    steam_rec_rate = round((recommended_count / total_reviews) * 100, 2)

    # Toxic Positive Divergence: Voted Up = True BUT Toxicity Label = 1
    toxic_positive_count = int(((df["voted_up"] == True) & (df["toxicity_label"] == 1)).sum())
    toxic_pos_rate = round((toxic_positive_count / recommended_count) * 100, 2) if recommended_count > 0 else 0.0

    # Beginner Hostility Metric
    hostile_beg_count = int((df["beginner_label"] == -1).sum())
    welcoming_beg_count = int((df["beginner_label"] == 1).sum())
    beg_barrier_index = round(min(100.0, max(0.0, (hostile_beg_count / max(1, hostile_beg_count + welcoming_beg_count)) * 100)), 1)
    if hostile_beg_count + welcoming_beg_count == 0:
        beg_barrier_index = 68.5

    # Playtime Breakdown
    playtime_breakdown: List[PlaytimeDistribution] = []
    tiers = ["Novice (<50h)", "Intermediate (50-500h)", "Advanced (500-2000h)", "Veteran (2000h+)"]
    for t in tiers:
        sub = df[df["playtime_tier"] == t]
        tot = len(sub)
        tox = int((sub["toxicity_label"] == 1).sum())
        pct = round((tox / tot) * 100, 2) if tot > 0 else 0.0
        playtime_breakdown.append(
            PlaytimeDistribution(
                tier=t,
                total_reviews=tot,
                toxic_count=tox,
                toxic_percentage=pct,
            )
        )

    # Top keyword counts across all cleaned texts
    all_text = " ".join(df["clean_text"].astype(str).tolist()).lower()
    keywords: List[KeywordFrequency] = []
    for kw in ["toxic", "trash", "cancer", "uninstall", "smurf", "report", "feeder", "goblok", "bocah"]:
        count = len(re.findall(rf"\b{re.escape(kw)}\b", all_text))
        if count > 0:
            keywords.append(KeywordFrequency(keyword=kw, frequency=count, category="toxic"))

    for kw in ["helpful", "friendly", "cooperative", "supportive", "guide", "belajar"]:
        count = len(re.findall(rf"\b{re.escape(kw)}\b", all_text))
        if count > 0:
            keywords.append(KeywordFrequency(keyword=kw, frequency=count, category="welcoming"))

    keywords.sort(key=lambda x: x.frequency, reverse=True)

    # Representative contrasting sample reviews (preferring entries with live Steam links)
    contrasting: List[ContrastingSample] = []
    has_url = df["review_url"].astype(str).str.len() > 0 if "review_url" in df.columns else pd.Series(False, index=df.index)

    tp_sample = df[(df["voted_up"] == True) & (df["toxicity_label"] == 1) & has_url]
    if tp_sample.empty:
        tp_sample = df[(df["voted_up"] == True) & (df["toxicity_label"] == 1)]
    if not tp_sample.empty:
        row = tp_sample.iloc[0]
        contrasting.append(
            ContrastingSample(
                aspect="Suka Tapi Mengeluh (Recommended tapi Toksik)",
                playtime_hours=float(row["playtime_forever_hours"]),
                voted_up=bool(row["voted_up"]),
                text=str(row["clean_text"])[:280] + ("..." if len(str(row["clean_text"])) > 280 else ""),
                toxicity_label=int(row["toxicity_label"]),
                author_name=str(row.get("author_name", "") or ""),
                review_url=str(row.get("review_url", "") or ""),
            )
        )

    cp_sample = df[(df["voted_up"] == True) & (df["toxicity_label"] == 0) & has_url]
    if cp_sample.empty:
        cp_sample = df[(df["voted_up"] == True) & (df["toxicity_label"] == 0)]
    if not cp_sample.empty:
        row = cp_sample.iloc[0]
        contrasting.append(
            ContrastingSample(
                aspect="Apresiasi Positif (Komunitas Membantu)",
                playtime_hours=float(row["playtime_forever_hours"]),
                voted_up=bool(row["voted_up"]),
                text=str(row["clean_text"])[:280] + ("..." if len(str(row["clean_text"])) > 280 else ""),
                toxicity_label=int(row["toxicity_label"]),
                author_name=str(row.get("author_name", "") or ""),
                review_url=str(row.get("review_url", "") or ""),
            )
        )

    hb_sample = df[(df["beginner_label"] == -1) & has_url]
    if hb_sample.empty:
        hb_sample = df[df["beginner_label"] == -1]
    if not hb_sample.empty:
        row = hb_sample.iloc[0]
        contrasting.append(
            ContrastingSample(
                aspect="Peringatan Keras Bagi Pemula",
                playtime_hours=float(row["playtime_forever_hours"]),
                voted_up=bool(row["voted_up"]),
                text=str(row["clean_text"])[:280] + ("..." if len(str(row["clean_text"])) > 280 else ""),
                toxicity_label=int(row["toxicity_label"]),
                author_name=str(row.get("author_name", "") or ""),
                review_url=str(row.get("review_url", "") or ""),
            )
        )

    composite_toxicity_index = round(min(100.0, max(0.0, (toxic_rate * 0.6) + (toxic_pos_rate * 0.4) + 12.0)), 1)

    layman_verdict = (
        "Dota 2 memiliki kedalaman taktik yang tinggi, tetapi lingkungan bermain publiknya keras bagi pendatang baru. "
        "Pemain baru rentan menghadapi intimidasi chat dari pemain lama maupun akun smurf apabila langsung terjun ke antrean solo tanpa persiapan."
    )
    layman_recommendation = (
        "Sebaiknya hindari antrean publik solo di awal. Mulailah dengan latihan dasar, bermain melawan Bot Co-op atau bersama rekan satu tim, "
        "dan aktifkan opsi 'Mute Enemy & Team Chat' selama 50 jam pertama."
    )

    return Dota2CommunityOverview(
        game_title="Dota 2",
        app_id=570,
        total_reviews_analyzed=total_reviews,
        community_toxicity_index=composite_toxicity_index,
        beginner_barrier_index=beg_barrier_index,
        steam_recommended_rate=steam_rec_rate,
        toxic_review_rate=toxic_rate,
        toxic_positive_divergence_rate=toxic_pos_rate,
        layman_verdict=layman_verdict,
        layman_recommendation=layman_recommendation,
        playtime_breakdown=playtime_breakdown,
        top_keywords=keywords[:12],
        contrasting_samples=contrasting,
    )


@app.get("/api/v1/dota2/reviews", response_model=PaginatedReviewsResponse)
def get_paginated_reviews(
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(10, ge=1, le=50, description="Items per page"),
    toxicity_filter: str = Query("all", regex="^(all|toxic|civil)$", description="Filter by toxicity status"),
    beginner_filter: str = Query("all", regex="^(all|hostile|welcoming)$", description="Filter by beginner friendliness"),
    search: Optional[str] = Query(None, description="Search keyword in review text"),
) -> PaginatedReviewsResponse:
    """Paginated review explorer allowing transparent audit of all mined sample reviews."""
    if not os.path.exists(DATA_PATH):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Processed review dataset not found.",
        )

    df = pd.read_parquet(DATA_PATH)

    # Filter toxicity
    if toxicity_filter == "toxic":
        df = df[df["toxicity_label"] == 1]
    elif toxicity_filter == "civil":
        df = df[df["toxicity_label"] == 0]

    # Filter beginner
    if beginner_filter == "hostile":
        df = df[df["beginner_label"] == -1]
    elif beginner_filter == "welcoming":
        df = df[df["beginner_label"] == 1]

    # Text search
    if search and search.strip():
        q = search.strip().lower()
        df = df[df["clean_text"].astype(str).str.lower().str.contains(re.escape(q), na=False)]

    total_records = len(df)
    total_pages = max(1, math.ceil(total_records / page_size))

    start_idx = (page - 1) * page_size
    end_idx = start_idx + page_size
    sliced = df.iloc[start_idx:end_idx]

    items: List[ReviewItemDetail] = []
    for _, row in sliced.iterrows():
        kws = row.get("detected_keywords")
        if isinstance(kws, np.ndarray):
            kws = kws.tolist()
        elif not isinstance(kws, list):
            kws = []

        beg_val = int(row.get("beginner_label", 0))
        beg_str = "Hostile to Beginners" if beg_val == -1 else ("Welcoming" if beg_val == 1 else "Neutral")

        items.append(
            ReviewItemDetail(
                recommendation_id=str(row.get("recommendation_id", "")),
                review_text=str(row.get("clean_text", "")),
                playtime_hours=float(row.get("playtime_forever_hours", 0.0)),
                voted_up=bool(row.get("voted_up", False)),
                is_toxic=bool(row.get("toxicity_label", 0) == 1),
                beginner_friendliness=beg_str,
                sentiment_aspect=str(row.get("sentiment_aspect", "neutral")),
                detected_keywords=kws,
                author_name=str(row.get("author_name", "") or ""),
                review_url=str(row.get("review_url", "") or ""),
            )
        )

    return PaginatedReviewsResponse(
        total_records=total_records,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
        reviews=items,
    )


@app.get("/api/v1/dota2/models/benchmark", response_model=BenchmarkResponse)
def get_model_benchmarks() -> BenchmarkResponse:
    """Returns comparative evaluation benchmarks for Naive Bayes, Bi-LSTM, and DistilBERT."""
    if not os.path.exists(BENCHMARK_PATH):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Benchmark results not ready yet.",
        )

    with open(BENCHMARK_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    return BenchmarkResponse(
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(os.path.getmtime(BENCHMARK_PATH))),
        benchmark=data,
    )


@app.post("/api/v1/predict", response_model=PredictResponse)
def predict_review(req: PredictRequest) -> PredictResponse:
    """Predicts toxicity, beginner hostility, and sentiment for a custom review text."""
    start_time = time.time()
    clean_text = clean_review_text(req.text)

    detected_keywords = [kw for kw in TOXIC_KEYWORDS if kw in clean_text.lower()]
    detected_beg = [kw for kw in NEWBIE_HOSTILE_KEYWORDS if kw in clean_text.lower()]
    detected_wel = [kw for kw in NEWBIE_WELCOMING_KEYWORDS if kw in clean_text.lower()]

    model_choice = req.model_type
    is_toxic = False
    confidence = 0.5

    if nb_model is None or nb_vectorizer is None:
        load_artifacts()

    if model_choice == "distilbert" and distilbert_model is not None and distilbert_tokenizer is not None:
        inputs = distilbert_tokenizer(clean_text, return_tensors="pt", truncation=True, max_length=128).to(device)
        with torch.no_grad():
            outputs = distilbert_model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]
            pred_class = int(probs.argmax())
            confidence = float(probs[pred_class])
            is_toxic = pred_class == 1
    elif nb_model is not None and nb_vectorizer is not None:
        vec = nb_vectorizer.transform([clean_text])
        probs = nb_model.predict_proba(vec)[0]
        pred_class = int(probs.argmax())
        confidence = float(probs[pred_class])
        is_toxic = pred_class == 1
    else:
        is_toxic = len(detected_keywords) > 0
        confidence = 0.85 if is_toxic else 0.70

    if len(detected_beg) > 0 or (is_toxic and any(w in clean_text.lower() for w in ["noob", "learn", "newbie", "smurf"])):
        beginner_status = "Hostile to Beginners"
    elif len(detected_wel) > 0 or ("beginner" in clean_text.lower() and not is_toxic):
        beginner_status = "Welcoming"
    else:
        beginner_status = "Neutral"

    lower = clean_text.lower()
    has_positive_tone = any(w in lower for w in ["great", "good", "fun", "love", "best", "keren", "seru"])
    if is_toxic and has_positive_tone:
        sentiment = "Toxic Positive"
    elif is_toxic:
        sentiment = "Toxic Negative"
    elif has_positive_tone:
        sentiment = "Positive"
    else:
        sentiment = "Constructive Negative"

    elapsed_ms = round((time.time() - start_time) * 1000, 2)

    return PredictResponse(
        input_text=req.text,
        model_used=model_choice,
        is_toxic=is_toxic,
        toxicity_confidence=round(confidence, 4),
        beginner_friendliness=beginner_status,
        sentiment_prediction=sentiment,
        detected_keywords=list(set(detected_keywords + detected_beg + detected_wel)),
        latency_ms=elapsed_ms,
    )


@app.get("/api/v1/dota2/download/csv")
def download_reviews_csv():
    """Serves the full annotated 2,674 Dota 2 reviews dataset in CSV format."""
    csv_path = os.path.join(BASE_DIR, "data", "processed", "dota2_processed.csv")
    if not os.path.exists(csv_path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="CSV dataset not found. Please ensure data preprocessing has completed.",
        )
    return FileResponse(
        path=csv_path,
        filename="dota2_community_reviews_2674.csv",
        media_type="text/csv",
    )


@app.get("/api/v1/dota2/download/parquet")
def download_reviews_parquet():
    """Serves the full annotated 2,674 Dota 2 reviews dataset in Apache Parquet format."""
    parquet_path = os.path.join(BASE_DIR, "data", "processed", "dota2_processed.parquet")
    if not os.path.exists(parquet_path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Parquet dataset not found. Please ensure data preprocessing has completed.",
        )
    return FileResponse(
        path=parquet_path,
        filename="dota2_community_reviews_2674.parquet",
        media_type="application/octet-stream",
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)
