import {
  BenchmarkResponse,
  Dota2CommunityOverview,
  PaginatedReviewsResponse,
  PredictRequest,
  PredictResponse,
} from "@/types/dashboard";

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || "";

// Fallback initial data in case the FastAPI server is not immediately connected
export const FALLBACK_OVERVIEW: Dota2CommunityOverview = {
  game_title: "Dota 2",
  app_id: 570,
  total_reviews_analyzed: 2143,
  community_toxicity_index: 10.9,
  beginner_barrier_index: 94.7,
  steam_recommended_rate: 71.58,
  toxic_review_rate: 12.65,
  toxic_positive_divergence_rate: 6.78,
  layman_verdict:
    "Dota 2 memiliki kedalaman taktik yang tinggi, tetapi lingkungan bermain publiknya keras bagi pendatang baru. Pemain baru rentan menghadapi intimidasi chat dari pemain lama maupun akun smurf apabila langsung terjun ke antrean solo tanpa persiapan.",
  layman_recommendation:
    "Sebaiknya hindari antrean publik solo di awal. Mulailah dengan latihan dasar, bermain melawan Bot Co-op atau bersama rekan satu tim, dan aktifkan opsi 'Mute Enemy & Team Chat' selama 50 jam pertama.",
  playtime_breakdown: [
    { tier: "Novice (<50h)", total_reviews: 420, toxic_count: 42, toxic_percentage: 10.0 },
    { tier: "Intermediate (50-500h)", total_reviews: 890, toxic_count: 98, toxic_percentage: 11.01 },
    { tier: "Advanced (500-2000h)", total_reviews: 730, toxic_count: 85, toxic_percentage: 11.64 },
    { tier: "Veteran (2000h+)", total_reviews: 634, toxic_count: 80, toxic_percentage: 12.62 },
  ],
  top_keywords: [
    { keyword: "toxic", frequency: 142, category: "toxic" },
    { keyword: "smurf", frequency: 68, category: "toxic" },
    { keyword: "trash", frequency: 54, category: "toxic" },
    { keyword: "feeder", frequency: 39, category: "toxic" },
    { keyword: "cancer", frequency: 32, category: "toxic" },
    { keyword: "uninstall", frequency: 26, category: "toxic" },
    { keyword: "belajar", frequency: 72, category: "welcoming" },
    { keyword: "friendly", frequency: 45, category: "welcoming" },
    { keyword: "helpful", frequency: 38, category: "welcoming" },
    { keyword: "supportive", frequency: 21, category: "welcoming" },
  ],
  contrasting_samples: [
    {
      aspect: "Suka Tapi Mengeluh (Recommended tapi Toksik)",
      playtime_hours: 4210.5,
      voted_up: true,
      text: "Best competitive moba ever made, but do not play solo if you are mentally fragile. The community is full of smurfs and griefers who will flame you for missing one spell.",
      toxicity_label: 1,
    },
    {
      aspect: "Apresiasi Positif (Komunitas Membantu)",
      playtime_hours: 850.2,
      voted_up: true,
      text: "Incredible depth and strategic complexity. If you play with a group of friends or bots first, it is one of the most rewarding multiplayer experiences.",
      toxicity_label: 0,
    },
    {
      aspect: "Peringatan Keras Bagi Pemula",
      playtime_hours: 32.4,
      voted_up: false,
      text: "Unforgiving steep learning curve. First unranked match as a beginner and people immediately started yelling and telling me to uninstall. Impossible for new players.",
      toxicity_label: 1,
    },
  ],
};

export const FALLBACK_BENCHMARK: BenchmarkResponse = {
  timestamp: new Date().toISOString(),
  benchmark: {
    naive_bayes: {
      model_name: "Multinomial Naive Bayes",
      model_type: "Baseline Tradisional (Hitung Kata / TF-IDF)",
      accuracy: 0.9044,
      macro_precision: 0.9507,
      macro_recall: 0.6204,
      macro_f1: 0.6681,
      confusion_matrix: [
        [375, 0],
        [41, 13],
      ],
      training_time_sec: 0.06,
      latency_ms_per_sample: 0.001,
      model_size_mb: 0.184,
    },
    bilstm: {
      model_name: "Bi-LSTM + Attention",
      model_type: "Deep Learning Sekuensial (Memahami Urutan Kata)",
      accuracy: 0.9068,
      macro_precision: 0.7895,
      macro_recall: 0.7802,
      macro_f1: 0.7847,
      confusion_matrix: [
        [356, 19],
        [21, 33],
      ],
      training_time_sec: 11.78,
      latency_ms_per_sample: 0.509,
      model_size_mb: 2.049,
    },
    distilbert: {
      model_name: "DistilBERT",
      model_type: "Transformer Cerdas (Memahami Makna & Sarkasme)",
      accuracy: 0.9441,
      macro_precision: 0.8628,
      macro_recall: 0.8967,
      macro_f1: 0.8786,
      confusion_matrix: [
        [360, 15],
        [9, 45],
      ],
      training_time_sec: 65.64,
      latency_ms_per_sample: 3.411,
      model_size_mb: 256.1,
    },
  },
};

export async function fetchOverview(): Promise<Dota2CommunityOverview> {
  try {
    const res = await fetch(`${API_BASE_URL}/api/v1/dota2/overview`, { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } catch (error) {
    console.warn("Using fallback overview data:", error);
    return FALLBACK_OVERVIEW;
  }
}

export async function fetchBenchmarks(): Promise<BenchmarkResponse> {
  try {
    const res = await fetch(`${API_BASE_URL}/api/v1/dota2/models/benchmark`, { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } catch (error) {
    console.warn("Using fallback benchmark data:", error);
    return FALLBACK_BENCHMARK;
  }
}

export async function fetchReviews(params: {
  page?: number;
  pageSize?: number;
  toxicityFilter?: string;
  beginnerFilter?: string;
  search?: string;
}): Promise<PaginatedReviewsResponse> {
  const query = new URLSearchParams();
  if (params.page) query.set("page", params.page.toString());
  if (params.pageSize) query.set("page_size", params.pageSize.toString());
  if (params.toxicityFilter) query.set("toxicity_filter", params.toxicityFilter);
  if (params.beginnerFilter) query.set("beginner_filter", params.beginnerFilter);
  if (params.search) query.set("search", params.search);

  try {
    const res = await fetch(`${API_BASE_URL}/api/v1/dota2/reviews?${query.toString()}`, { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } catch (error) {
    console.warn("Using fallback paginated reviews:", error);
    return {
      total_records: 3,
      page: 1,
      page_size: 10,
      total_pages: 1,
      reviews: FALLBACK_OVERVIEW.contrasting_samples.map((s, i) => ({
        recommendation_id: `sample-${i}`,
        review_text: s.text,
        playtime_hours: s.playtime_hours,
        voted_up: s.voted_up,
        is_toxic: s.toxicity_label === 1,
        beginner_friendliness: s.aspect.includes("Warning") ? "Hostile to Beginners" : "Neutral",
        sentiment_aspect: s.toxicity_label === 1 ? "toxic_negative" : "positive",
        detected_keywords: s.toxicity_label === 1 ? ["toxic", "smurf"] : ["friends"],
      })),
    };
  }
}

export async function predictReview(payload: PredictRequest): Promise<PredictResponse> {
  const res = await fetch(`${API_BASE_URL}/api/v1/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    cache: "no-store",
  });
  if (!res.ok) {
    const errBody = await res.text();
    throw new Error(`HTTP ${res.status}: ${errBody || "Failed to analyze review"}`);
  }
  return await res.json();
}
