export interface PlaytimeDistribution {
  tier: string;
  total_reviews: number;
  toxic_count: number;
  toxic_percentage: number;
}

export interface KeywordFrequency {
  keyword: string;
  frequency: number;
  category: "toxic" | "welcoming" | "hostile";
}

export interface ContrastingSample {
  aspect: string;
  playtime_hours: number;
  voted_up: boolean;
  text: string;
  toxicity_label: number;
  author_name?: string;
  review_url?: string;
}

export interface ReviewItemDetail {
  recommendation_id: string;
  review_text: string;
  playtime_hours: number;
  voted_up: boolean;
  is_toxic: boolean;
  beginner_friendliness: string;
  sentiment_aspect: string;
  detected_keywords: string[];
  author_name?: string;
  review_url?: string;
}

export interface PaginatedReviewsResponse {
  total_records: number;
  page: number;
  page_size: number;
  total_pages: number;
  reviews: ReviewItemDetail[];
}

export interface Dota2CommunityOverview {
  game_title: string;
  app_id: number;
  total_reviews_analyzed: number;
  community_toxicity_index: number;
  beginner_barrier_index: number;
  steam_recommended_rate: number;
  toxic_review_rate: number;
  toxic_positive_divergence_rate: number;
  layman_verdict: string;
  layman_recommendation: string;
  playtime_breakdown: PlaytimeDistribution[];
  top_keywords: KeywordFrequency[];
  contrasting_samples: ContrastingSample[];
}

export interface ModelMetric {
  model_name: string;
  model_type: string;
  accuracy: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1: number;
  confusion_matrix: number[][];
  training_time_sec: number;
  latency_ms_per_sample: number;
  model_size_mb: number;
}

export interface BenchmarkResponse {
  timestamp: string;
  benchmark: Record<string, ModelMetric>;
}

export type ModelEngine = "naive_bayes" | "bilstm" | "distilbert" | "ensemble";

export interface PredictRequest {
  text: string;
  model_type: ModelEngine;
}

export interface PredictResponse {
  input_text: string;
  model_used: string;
  is_toxic: boolean;
  toxicity_confidence: number;
  beginner_friendliness: "Welcoming" | "Neutral" | "Hostile to Beginners";
  sentiment_prediction: "Positive" | "Constructive Negative" | "Toxic Positive" | "Toxic Negative";
  detected_keywords: string[];
  latency_ms: number;
}
