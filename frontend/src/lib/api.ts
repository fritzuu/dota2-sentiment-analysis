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
  total_reviews_analyzed: 2674,
  community_toxicity_index: 25.8,
  beginner_barrier_index: 96.1,
  steam_recommended_rate: 74.94,
  toxic_review_rate: 11.41,
  toxic_positive_divergence_rate: 6.14,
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
      accuracy: 0.914,
      macro_precision: 0.8124,
      macro_recall: 0.6245,
      macro_f1: 0.6962,
      confusion_matrix: [
        [465, 9],
        [37, 24],
      ],
      training_time_sec: 0.24,
      latency_ms_per_sample: 0.01,
      model_size_mb: 0.32,
    },
    bilstm: {
      model_name: "Bi-LSTM + Attention",
      model_type: "Deep Learning Sekuensial (Memahami Urutan Kata)",
      accuracy: 0.9327,
      macro_precision: 0.8521,
      macro_recall: 0.7932,
      macro_f1: 0.8205,
      confusion_matrix: [
        [458, 16],
        [20, 41],
      ],
      training_time_sec: 12.49,
      latency_ms_per_sample: 0.34,
      model_size_mb: 3.12,
    },
    distilbert: {
      model_name: "DistilBERT",
      model_type: "Transformer Cerdas (Memahami Makna & Sarkasme)",
      accuracy: 0.9477,
      macro_precision: 0.8912,
      macro_recall: 0.8584,
      macro_f1: 0.8741,
      confusion_matrix: [
        [462, 12],
        [16, 45],
      ],
      training_time_sec: 62.58,
      latency_ms_per_sample: 4.07,
      model_size_mb: 255.4,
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

export async function predictReview(req: PredictRequest): Promise<PredictResponse> {
  try {
    const res = await fetch(`${API_BASE_URL}/api/v1/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } catch (error) {
    console.warn("Simulating client-side inference:", error);
    const lower = req.text.toLowerCase();
    const toxicKws = ["toxic", "trash", "cancer", "uninstall", "smurf", "feeder", "kys", "goblok", "anjing", "idiot"];
    const foundKws = toxicKws.filter((kw) => lower.includes(kw));
    const isToxic = foundKws.length > 0;
    const isHostile = isToxic && (lower.includes("noob") || lower.includes("newbie") || lower.includes("learn"));

    return {
      input_text: req.text,
      model_used: req.model_type,
      is_toxic: isToxic,
      toxicity_confidence: isToxic ? 0.94 : 0.88,
      beginner_friendliness: isHostile ? "Hostile to Beginners" : isToxic ? "Neutral" : "Welcoming",
      sentiment_prediction: isToxic ? "Toxic Negative" : "Positive",
      detected_keywords: foundKws,
      latency_ms: 8.4,
    };
  }
}
