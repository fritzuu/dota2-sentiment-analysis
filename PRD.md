# Product Requirement Document (PRD)

## Project Name: SteamGuard / SafePlay – "Toxic vs Ramah Pemula" Game Community Index & Sentiment Predictor

- **Document Version:** 1.0.0
- **Target Release:** Q1 2026 / Data Mining Team-Based Milestone
- **Status:** Approved / Ready for Implementation
- **Author:** Data Science & Engineering Squad

---

## 1. Executive Summary & Critical Problem Analysis

### 1.1 Problem Statement
Gamer pemula (*newbie*) sering mengalami *buyer's remorse* dan trauma psikologis saat mencoba game baru bergenre kompetitif/multiplayer. Alih-alih mendapatkan hiburan, mereka disambut oleh pelecehan verbal (*toxic chat*), *smurfing*, intimidasi, serta *gatekeeping* yang agresif dari pemain veteran. 

Meskipun Steam memiliki rating agregat ("Overwhelmingly Positive" / "Mixed"), metrik tersebut **gagal merefleksikan kondisi sosial komunitas bagi pemula**. Review bintang 5 seringkali ditulis oleh pemain veteran dengan 3.000+ jam bermain yang sudah kebal terhadap toksisitas, sedangkan review negatif pemula tenggelam dalam algoritma rekomendasi.

### 1.2 Critical Reality Check & Dataset Feasibility
> [!IMPORTANT]
> **Catatan Kritis Arsitektur & Ketersediaan Data:**
> Usulan awal menyebutkan scraping Steam Reviews untuk game: *Dota 2*, *Valorant*, dan *Mobile Legends*.
> 1. **Valorant** didistribusikan secara eksklusif via Riot Client (tidak memiliki halaman penjualan maupun review publik di Steam Store).
> 2. **Mobile Legends: Bang Bang (MLBB)** adalah game mobile murni (didistribusikan via Google Play Store / Apple App Store, bukan Steam).
> 
> **Rekomendasi Solusi & Standarisasi Dataset:**
> Demi menjaga keabsahan metodologi ilmiah data mining dan konsistensi skema data, dataset difokuskan pada **Steam Review API** resmi dengan membandingkan game kompetitif berprofil tinggi (*high toxicity risk*) vs game co-op ramah pemula (*wholesome/supportive community benchmark*):
> - **Kategori Kompetitif (Toxicity Benchmark):**
>   - *Dota 2* (Steam AppID: `570`) – Benchmark MOBA dengan reputasi barrier & toxicity tinggi.
>   - *Counter-Strike 2* (Steam AppID: `730`) – FPS kompetitif legendaris.
>   - *Rust* (AppID: `252490`) – Survival PvP dengan interaksi sosial tanpa filter.
>   - *Apex Legends* (Steam AppID: `1172470`) – Battle Royale kompetitif.
> - **Kategori Ramah Pemula (Beginner-Friendly Benchmark):**
>   - *Deep Rock Galactic* (Steam AppID: `548430`) – Komunitas co-op paling suportif terhadap *greenbeards* (pemula).
>   - *Warframe* (Steam AppID: `230410`) – Terkenal dengan budaya *mentorship* pemain lama ke pemain baru.
>   - *Terraria* / *Stardew Valley* – Baseline non-toxic kontrol.
> 
> *(Catatan: Arsitektur scraper dirancang modular, sehingga jika review Valorant atau MLBB ingin dimasukkan di masa mendatang, modul scraper Reddit/Google Play dapat dipasang sebagai ekstensi).*

---

## 2. Product Objectives & Target Metrics

### 2.1 Core Objectives
1. **Automated Scraping & Preprocessing Pipeline:** Menambang puluhan ribu review pengguna Steam secara terstruktur via Steam Web API dengan atribut jam bermain (*playtime*), status rekomendasi, dan teks ulasan.
2. **Multi-Aspect NLP Classification:**
   - Tidak sekadar sentimen biner (Positif vs Negatif), melainkan klasifikasi multi-label:
     - **Sentiment:** Positive / Neutral / Negative
     - **Toxicity Label:** Toxic / Civil (Non-toxic)
     - **Beginner Friendliness:** Hostile (Kasar/Menolak Pemula) / Neutral / Welcoming (Membimbing)
3. **Benchmarking Algoritma (3-Tier Modeling):**
   - **Baseline:** Multinomial Naive Bayes (TF-IDF N-Gram).
   - **Deep Learning:** Bidirectional LSTM (Bi-LSTM) with Word Embeddings.
   - **Transformer:** DistilBERT (Fine-tuned transformer untuk efisiensi komputasi & akurasi kontekstual).
4. **Interactive "Calm Luxury" Prototype Dashboard:**
   - Menyajikan *Community Toxicity Index (0–100)*, *Beginner Barrier Score*, *Playtime vs Toxicity Correlation*, serta *Live Review Simulator*.

### 2.2 Success Metrics (KPIs)
| Dimensi | Metrik | Target Minimal | Target Ideal |
|---|---|---|---|
| **NLP Model** | Macro F1-Score (Toxicity) | $\ge 0.78$ | $\ge 0.88$ (DistilBERT) |
| **NLP Model** | Macro F1-Score (Beginner-Friendly) | $\ge 0.75$ | $\ge 0.85$ (DistilBERT) |
| **Inference Speed** | API Latency per Review | $< 150\text{ ms}$ (CPU) | $< 40\text{ ms}$ (Quantized ONNX) |
| **Dataset Volume** | Total Sample Review Bersih | $\ge 15.000$ review | $\ge 50.000$ review terkurasi |
| **Data Quality** | Cohen's Kappa Inter-Annotator Agreement | $\kappa \ge 0.70$ | $\kappa \ge 0.82$ |
| **UI/UX Performance** | Web Vitals & Load Time | LCP $< 2.0\text{ s}$, Dark-First | 60 FPS Micro-interactions |

---

## 3. User Personas & User Stories

### 3.1 User Personas
1. **Aris (19) – Gamer Pemula / Casual Player:**
   - Ingin mencoba game multiplayer seru di Steam tapi takut dimaki rekan satu tim atau stres karena tidak mengerti mekanik dasar.
   - Memerlukan rating objektif: *"Apakah game ini aman untuk saya pelajari sendirian?"*
2. **Nadia (24) – Mahasiswa Data Mining / NLP Researcher:**
   - Ingin membandingkan performa model klasifikasi teks tradisional (Naive Bayes) vs Deep Learning (Bi-LSTM) vs Transformer (DistilBERT) pada data *real-world* dengan banyak bahasa gaul, sarkasme, dan singkatan gamer.
3. **Rian (27) – Komunitas Esports Manager / Game Developer:**
   - Ingin menganalisis sentimen komunitas untuk merancang *onboarding system* dan kebijakan moderasi yang lebih efektif.

### 3.2 Key User Stories
- *Sebagai gamer pemula*, saya ingin melihat skor "Tingkat Ketoksikan" dan "Kemudahan Belajar" sebuah game sebelum membeli/mengunduh, agar waktu dan uang saya tidak terbuang sia-sia.
- *Sebagai pengguna*, saya ingin memasukkan ulasan teks kustom ke dalam simulator, agar saya bisa melihat apakah review tersebut terdeteksi sebagai toksik atau ramah pemula secara real-time.
- *Sebagai data scientist*, saya ingin melihat komparasi metrik (Precision, Recall, F1, Latency, Model Size) ketiga model secara transparan di dashboard.

---

## 4. System Architecture & Tech Stack

Mengacu pada standar **Modern UI/UX 2026** dan **Automated Clean Code Architecture**:

```mermaid
flowchart TD
    subgraph Data Layer
        A[Steam Web API: store.steampowered.com/appreviews] --> B[Data Pipeline / Python Scraper]
        B --> C[Preprocessing: Cleansing, Tokenization, Slang Normalizer]
        C --> D[(Processed Review Datasets: Parquet / SQLite)]
    end

    subgraph Modeling & ML Engine
        D --> E[Feature Extraction: TF-IDF / Embeddings]
        E --> F1[Baseline: Multinomial Naive Bayes]
        E --> F2[Deep Learning: Bi-LSTM + Attention]
        E --> F3[Transformer: Fine-Tuned DistilBERT]
        F1 & F2 & F3 --> G[Model Evaluation & ONNX Quantization]
    end

    subgraph Backend API Service (FastAPI)
        G --> H[FastAPI Inference Engine & Aggregator]
        H --> I[Pydantic v2 Strict Type Contracts]
        I --> J[REST API Endpoints: /api/v1/games, /api/v1/predict]
    end

    subgraph Frontend Client (Next.js 15)
        J --> K[Next.js App Router + TypeScript]
        K --> L[Calm Luxury UI: Tailwind CSS v4 + Radix UI + Lucide]
        L --> M[Bento Grid Dashboard & Live Review Simulator]
    end
```

### 4.1 Tech Stack Matrix
- **Data Scraping & Mining:** Python 3.11+, Requests, Asyncio, Pandas, Polars.
- **NLP & Modeling:** Scikit-Learn, PyTorch, Hugging Face Transformers (`distilbert-base-uncased` atau `distilbert-base-multilingual-cased`), ONNX Runtime.
- **Backend API:** FastAPI, Pydantic v2, Uvicorn, SQLite/DuckDB (untuk query analitik review berkecepatan tinggi).
- **Frontend Dashboard:** Next.js 15 (App Router), React 19, TypeScript strict mode, Tailwind CSS v4, Radix UI Primitives, Lucide Icons, Framer Motion, Recharts.
- **Code Quality & CI:** Biome / ESLint + Prettier, Pytest, Static Type Checking (`tsc --noEmit`, `mypy`).

---

## 5. Data Pipeline & Labeling Methodology

### 5.1 Data Acquisition (Steam Review API)
Steam menyediakan endpoint publik yang efisien dan legal tanpa risiko IP ban (selama mematuhi rate limit):
```http
GET https://store.steampowered.com/appreviews/{appid}?json=1&filter=recent&language=all&num_per_page=100&cursor=*
```
Data yang diambil meliputi:
- `recommendationid`: ID unik ulasan
- `review`: Teks ulasan lengkap
- `voted_up`: Boolean (1 = Recommended, 0 = Not Recommended)
- `votes_up` & `votes_funny`: Social validation
- `author.playtime_forever`: Total jam bermain dalam menit
- `author.playtime_at_review`: Jam bermain saat review ditulis
- `timestamp_created`: Waktu review dibuat

### 5.2 Preprocessing & Text Normalization
1. **Language Filtering:** Deteksi bahasa (English & Indonesian review stream).
2. **Text Cleaning:**
   - Menghapus format Steam formatting (`[h1]`, `[b]`, `[table]`, ASCII art copypasta).
   - Menghapus URL, mention, dan karakter non-alfanumerik berlebih.
   - Lowercasing & whitespace normalization.
3. **Gaming Slang & Toxicity Lexicon Normalization:**
   - Kamus slang gamer: *"dogwater", "noob", "trash", "ez", "uninstall", "kys", "smurf", "bocah", "goblok", "sampah", "tutor dek"*.
   - Handling Negation: *"not toxic at all"* $\neq$ *"toxic"*.

### 5.3 Ground Truth Labeling Strategy
Untuk melatih model supervised learning dengan keandalan tinggi:
1. **Rule-Based Semi-Supervised Bootstrapping:** Menggunakan kamus leksikon toksisitas dan kata kunci *newbie/learning-curve* untuk anotasi awal otomatis.
2. **Human-in-the-Loop Validation:** Validasi manual acak (*random stratified sample*) sebanyak minimal 2.000 ulasan oleh 2 annotator independen untuk menghitung Cohen's Kappa inter-annotator score.
3. **Target Labels:**
   - `toxicity_label`: `0` (Civil/Constructive), `1` (Toxic/Abusive/Harassment)
   - `beginner_friendly_label`: `-1` (Hostile to Beginners), `0` (Neutral/Irrelevant), `1` (Welcoming/Helpful to Beginners)

---

## 6. Machine Learning Algorithm Specification

### 6.1 Model 1: Multinomial Naive Bayes (Baseline)
- **Representasi Teks:** TF-IDF Vectorizer (unigram + bigram, sublinear TF scaling, max features 10.000).
- **Keunggulan:** Training sangat cepat ($< 5$ detik), memori rendah, *explainable feature log-probabilities*.
- **Kelemahan:** Mengabaikan urutan kata, rentan terhadap sarkasme dan negasi kompleks.

### 6.2 Model 2: Bidirectional LSTM with Attention (Deep Learning)
- **Arsitektur:**
  - Embedding Layer (Dimensi: 128 / 300 GloVe / FastText).
  - Spatial Dropout (0.2).
  - Bi-LSTM Layer (Hidden units: 128, bidirectional = 256 output).
  - Self-Attention Mechanism (fokus pada token penentu seperti "hostile", "smurf", "flame").
  - Dense Layer dengan Dropout (0.3) + Sigmoid/Softmax Output.
- **Keunggulan:** Memahami dependensi sekuensial dan konteks kata sebelum/sesudah.

### 6.3 Model 3: DistilBERT (Transformer - State of the Art)
- **Model Checkpoint:** `distilbert-base-uncased` (atau `distilbert-base-multilingual-cased`).
- **Fine-Tuning:**
  - Sequence Classification Head with Cross-Entropy Loss / Binary Cross-Entropy.
  - Learning Rate: $2 \times 10^{-5}$ dengan AdamW optimizer dan linear warmup scheduler.
  - Epochs: 3–4 epochs dengan Early Stopping berdasarkan Validation Loss.
- **Keunggulan:** Pemahaman semantik tingkat tinggi, mampu menangani nuansa kalimat rumit dan konteks tersembunyi.
- **Deployment:** Model diekspor ke format ONNX + Int8 Dynamic Quantization untuk inferensi ultra-cepat ($< 30\text{ ms}$) pada server CPU.

### 6.4 Model Evaluation & Comparison Matrix
Setiap model akan dinilai secara kuantitatif berdasarkan kriteria berikut di dashboard:
1. **Accuracy**
2. **Precision, Recall, & F1-Score (Macro & Weighted)**
3. **Confusion Matrix & ROC-AUC Curve**
4. **Inference Latency (ms per 100 requests)**
5. **Model Artifact Size (MB)**

---

## 7. Product Features & Dashboard Specification

Dasbor mengusung arsitektur **Asymmetric Bento Grid** dengan filosofi **Calm Luxury** (Dark-mode first, `#050505`, garis batas tipis `border-white/10`, dan kaca halus `backdrop-blur-xl`).

### 7.1 Feature Breakdown

#### 1. Game Toxicity Leaderboard & Index Rating (Hero Bento Unit)
- **Komponen Visual:** Skor gauge interaktif (0 - 100) dengan indikator status:
  - `0 - 25`: *Sanctuary* (Sangat Ramah, minim toksisitas).
  - `26 - 50`: *Tolerable* (Toksisitas wajar, masih ramah pemula).
  - `51 - 75`: *Rough Waters* (Toksisitas sedang, disarankan main bersama teman).
  - `76 - 100`: *Hazard Zone* (Sangat toksik, *gatekeeping* ekstrem bagi pemula).
- **Metric Badges:**
  - **Toxicity Rate:** % ulasan terdeteksi toksik.
  - **Newbie Hostility Rate:** % ulasan yang mengeluhkan intimidasi pada pemain baru.
  - **Veteran Fatigue Index:** Korelasi jam bermain tinggi ($> 1000$ jam) dengan sentimen negatif.

#### 2. Deep Dive Game Analysis (Detailed Bento Cards)
- **Card A (Sentiment vs Toxicity Divergence):** Grafik scatter perbandingan ulasan positif vs negatif vs label toksik. Menyoroti fenomena ulasan *"Recommended tapi Komunitas Busuk"*.
- **Card B (Playtime Horizon vs Toxic Encounter):** Line chart probabilitas pemain menghadapi toksisitas berdasarkan jam bermain ($0-10$ jam, $10-50$ jam, $100+$ jam).
- **Card C (Toxic & Supportive Keyword Cluster):** Interactive radar / chip cloud kata-kata paling sering muncul (misal: "flame", "trash talk", "helpful veterans", "welcoming discord").

#### 3. Real-Time Review Simulator ("The Toxicity Inspector")
- Input teks interaktif tempat pengguna dapat mengetik atau menempel review game.
- Hasil inferensi real-time menampilkan prediksi dari ketiga model (Naive Bayes vs LSTM vs DistilBERT) secara berdampingan:
  - *Toxicity Score (% confidence)*
  - *Beginner-Friendliness Label*
  - *Highlighted Attention Keywords* (kata yang memicu skor toksik).

#### 4. Model Lab & Benchmark Arena
- Tab khusus akademis/teknis yang menampilkan tabel perbandingan metrik ilmiah:
  - Confusion Matrix interaktif.
  - Latency vs F1-Score tradeoff.
  - Training loss & validation loss curves.

---

## 8. UI/UX Design System Specifications

Sesuai standar antarmuka 2026:
- **Color Palette:**
  - Base Background: `bg-[#050505]` / `bg-neutral-950`
  - Card Surfaces: `bg-neutral-900/40` dengan `backdrop-blur-xl`
  - Subtle Borders: `border border-white/10 hover:border-white/20 transition-colors`
  - Accent Safe (Ramah): Emerald Green (`text-emerald-400`, `bg-emerald-500/10`, `border-emerald-500/20`)
  - Accent Warning: Amber Gold (`text-amber-400`, `bg-amber-500/10`)
  - Accent Toxic (Hazard): Crimson Rose (`text-rose-500`, `bg-rose-500/10`, `border-rose-500/30`)
- **Typography:**
  - Heading: Clean Modern Sans-Serif (Geist Sans / Inter / Plus Jakarta Sans) dengan `tracking-tight`.
  - Numbers/Metrics: Monospace (Geist Mono / JetBrains Mono) untuk *tabular data display*.
- **Micro-Interactions:**
  - Cursor hover border glow pada Bento Cards.
  - Tactile slider dan smooth spring animation menggunakan Framer Motion.
  - Empty states, loading skeleton, dan error boundary visual yang elegan.

---

## 9. Implementation Roadmap & Milestones

```mermaid
gantt
    title Roadmap Pengerjaan Proyek (4 Sprint)
    dateFormat  YYYY-MM-DD
    section Sprint 1: Data Mining
    Setup Environment & Steam API Scraper        :2026-11-25, 4d
    Scraping Game Data & Preprocessing Pipeline :2026-11-29, 5d
    Ground Truth Annotation & Validation        :2026-12-04, 4d
    section Sprint 2: Modeling
    Multinomial Naive Bayes Baseline Pipeline    :2026-12-08, 3d
    Bi-LSTM Implementation & Embedding Tuning   :2026-12-11, 4d
    DistilBERT Fine-Tuning & Evaluation Matrix   :2026-12-15, 5d
    section Sprint 3: Backend & API
    FastAPI Inference Engine & Pydantic Schemas :2026-12-20, 4d
    ONNX Export & Latency Optimization           :2026-12-24, 3d
    section Sprint 4: Dashboard UI
    Next.js Calm Luxury Bento Grid Setup        :2026-12-27, 4d
    Simulator & Visualization Integration        :2026-12-31, 5d
    End-to-End Testing & Verification           :2027-01-05, 3d
```

### Rincian Fase:
1. **Fase 1: Data Acquisition & Preprocessing (Sprint 1)**
   - Script scraper otomatis untuk Steam AppID terpilih (Dota 2, CS2, Rust, Apex vs Deep Rock Galactic, Warframe).
   - Ekstraksi dan pembersihan 20.000+ review.
   - Normalisasi teks dan penyimpanan ke format Parquet/SQLite.
2. **Fase 2: Experimentation & Model Benchmarking (Sprint 2)**
   - Pembangunan pipeline pelatihan Naive Bayes, Bi-LSTM, dan DistilBERT.
   - Evaluasi metrik (Precision, Recall, F1, Latency, Loss).
   - Analisis galat (*Error Analysis*) pada kasus sarkasme dan slang gamer.
3. **Fase 3: API & Serving Layer (Sprint 3)**
   - Pembuatan REST API dengan FastAPI + Pydantic v2.
   - Konversi model terbaik ke ONNX Runtime untuk inferensi CPU berkecepatan tinggi.
4. **Fase 4: Modern Bento Dashboard & Final Delivery (Sprint 4)**
   - Pembangunan antarmuka Next.js + Tailwind CSS v4 + Radix UI.
   - Visualisasi rating ketoksikan komunitas, leaderboard, dan live review simulator.
   - Verifikasi performa, audit kode, dan penyusunan laporan akhir.

---

## 10. Risk Analysis & Mitigation Strategies

| Risiko | Probabilitas | Dampak | Strategi Mitigasi |
|---|---|---|---|
| **Steam API Rate Limiting (HTTP 429)** | Sedang | Sedang | Gunakan exponential backoff, request delay ($1.0-1.5$ detik), serta caching cursor pagination ke database lokal. |
| **Sarcasm & Gamer Irony** (Contoh: "Recommended: Game ini merusak hidup saya, 10/10") | Tinggi | Tinggi | DistilBERT dengan bidirectional context attention untuk menangkap polaritas semantik; sertakan fitur tabular *playtime* sebagai auxiliary signal. |
| **Multilingual & Indonesian Slang Drift** | Tinggi | Sedang | Gunakan tokenizer subword (WordPiece) dan dictionary normalisasi slang Indonesia/Inggris sebelum tahap tokenisasi. |
| **Overfitting pada Model Deep Learning** | Sedang | Tinggi | Implementasikan Spatial Dropout, Weight Decay ($0.01$), dan Early Stopping berbasis validation loss. |

---

## 11. Definition of Done (DoD)
Proyek ini dinyatakan tuntas jika memenuhi kriteria berikut:
1. [ ] Scraper berhasil mengumpulkan minimal $15.000$ review terdistribusi seimbang dari game kompetitif dan ramah pemula.
2. [ ] Ketiga model (Naive Bayes, Bi-LSTM, DistilBERT) berhasil dilatih dan dievaluasi dengan tabel metrik komparasi lengkap.
3. [ ] FastAPI endpoint melayani request prediksi dengan skema Pydantic v2 dan waktu respon $< 150\text{ ms}$.
4. [ ] Dashboard Bento Grid berjalan lancar di browser dengan dark mode modern, responsif, dan bebas error linting/tipe.
5. [ ] Dokumentasi kode, arsitektur data, dan panduan reproduksi eksperimen tersedia lengkap.
