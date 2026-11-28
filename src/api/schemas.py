"""
Pydantic v2 Strict Data Contracts & Schemas for Dota 2 Toxicity & Sentiment API.
"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class PlaytimeDistribution(BaseModel):
    tier: str = Field(..., description="Playtime tier (e.g. Novice, Veteran)")
    total_reviews: int = Field(..., description="Number of reviews in this tier")
    toxic_count: int = Field(..., description="Number of toxic reviews")
    toxic_percentage: float = Field(..., description="Percentage of reviews that are toxic")


class KeywordFrequency(BaseModel):
    keyword: str
    frequency: int
    category: Literal["toxic", "welcoming", "hostile"]


class ContrastingSample(BaseModel):
    aspect: str
    playtime_hours: float
    voted_up: bool
    text: str
    toxicity_label: int
    author_name: str = ""
    review_url: str = ""


class ReviewItemDetail(BaseModel):
    recommendation_id: str
    review_text: str
    playtime_hours: float
    voted_up: bool
    is_toxic: bool
    beginner_friendliness: str
    sentiment_aspect: str
    detected_keywords: List[str]
    author_name: str = ""
    review_url: str = ""


class PaginatedReviewsResponse(BaseModel):
    total_records: int
    page: int
    page_size: int
    total_pages: int
    reviews: List[ReviewItemDetail]


class Dota2CommunityOverview(BaseModel):
    game_title: str = "Dota 2"
    app_id: int = 570
    total_reviews_analyzed: int
    community_toxicity_index: float = Field(
        ..., ge=0, le=100, description="Normalized 0-100 Community Toxicity Index"
    )
    beginner_barrier_index: float = Field(
        ..., ge=0, le=100, description="Normalized 0-100 Beginner Learning Barrier Score"
    )
    steam_recommended_rate: float = Field(..., description="Official Steam Recommended %")
    toxic_review_rate: float = Field(..., description="Analyzed % of reviews with toxic behavior")
    toxic_positive_divergence_rate: float = Field(
        ..., description="% of reviews that voted 'Recommended' yet contain severe toxicity"
    )
    layman_verdict: str = Field(
        ..., description="Vonis bahasa manusiawi yang mudah dipahami orang awam"
    )
    layman_recommendation: str = Field(
        ..., description="Langkah konkret praktis bagi pemain pemula"
    )
    playtime_breakdown: List[PlaytimeDistribution]
    top_keywords: List[KeywordFrequency]
    contrasting_samples: List[ContrastingSample]


class ModelMetric(BaseModel):
    model_name: str
    model_type: str
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    confusion_matrix: List[List[int]]
    training_time_sec: float
    latency_ms_per_sample: float
    model_size_mb: float


class BenchmarkResponse(BaseModel):
    timestamp: str
    benchmark: Dict[str, ModelMetric]


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=2, max_length=2000, description="Review text to analyze")
    model_type: Literal["naive_bayes", "bilstm", "distilbert", "ensemble"] = Field(
        default="distilbert", description="Model engine to use for prediction"
    )


class PredictResponse(BaseModel):
    input_text: str
    model_used: str
    is_toxic: bool
    toxicity_confidence: float = Field(..., ge=0.0, le=1.0)
    beginner_friendliness: Literal["Welcoming", "Neutral", "Hostile to Beginners"]
    sentiment_prediction: Literal["Positive", "Constructive Negative", "Toxic Positive", "Toxic Negative"]
    detected_keywords: List[str]
    latency_ms: float
