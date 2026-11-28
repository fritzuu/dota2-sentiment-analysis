# SteamGuard: Analisis Sentimen & Prediksi Review Game Dota 2 "Toxic vs Ramah Pemula"

Platform data mining dan sentiment intelligence untuk mengukur **Tingkat Ketoksikan Komunitas** (*Community Toxicity Index*) dan **Tingkat Kesulitan Adaptasi Pemula** (*Beginner Barrier Index*) pada game **Dota 2 (Steam AppID: 570)** berdasarkan ribuan ulasan Steam nyata.

---

## 🚀 Fitur Utama

1. **Scraping Terstruktur Steam Review API:**
   - Menambang ulasan Dota 2 secara otomatis via Steam Ajax Review API (`/ajaxappreviews/570`).
   - Menyimpan atribut jam bermain total (*playtime forever*), status rekomendasi (*voted up*), dan bobot ulasan.
2. **Text Preprocessing & Multi-Aspect NLP:**
   - Pembersihan formatting Steam BBCode, URL, ASCII art copypasta, dan normalisasi slang gamer (Inggris & Indonesia).
   - Multi-dimensi: Sentimen (Positif/Negatif), Toksisitas (Civil/Toxic), dan Ramah Pemula (Welcoming/Hostile).
   - Mengungkap fenomena **"Toxic-Positive Bias"** (review diberi *Recommended*, namun isinya memperingatkan komunitas yang kejam).
3. **Benchmarking 3 Tingkat Algoritma:**
   - **Baseline:** Multinomial Naive Bayes (TF-IDF N-Gram 1-2).
   - **Deep Learning:** Bidirectional LSTM (Bi-LSTM) dengan Attention Mechanism (PyTorch MPS/CPU).
   - **Transformer (SOTA):** Fine-tuned DistilBERT Sequence Classifier.
4. **Calm Luxury Bento Dashboard (Next.js 16 + Tailwind CSS v4):**
   - Tampilan Dark-Mode first (`#050505`) dengan aksen kaca halus (*backdrop blur*), border tipis (*1px border-white/10*), dan Asymmetric Bento Grid.
   - **Community Toxicity Gauge (0–100)** & **Beginner Barrier Score (94.3 / 100)**.
   - **Playtime vs Toxic Encounter Horizon** (Novice vs Intermediate vs Advanced vs Veteran).
   - **Live Review Simulator:** Uji prediksi ulasan kustom secara langsung dengan model pilihan.
   - **Model Evaluation Arena:** Tabel metrik akurasi, Macro F1, latensi, dan ukuran model.

---

## 📊 Hasil Evaluasi Model

| Algoritma | Tipe Model | Accuracy | Macro F1 | Latensi (ms/req) | Ukuran Model |
|---|---|---|---|---|---|
| **Multinomial Naive Bayes** | Statistical Baseline | 87.77% | 0.5411 | 0.01 ms | 0.28 MB |
| **Bi-LSTM + Attention** | Deep Neural Sequence | **90.96%** | **0.7854** | 1.07 ms | 3.12 MB |
| **DistilBERT** | Pretrained Transformer | 88.83% | 0.6077 | 5.61 ms | 255.4 MB |

---

## 🛠️ Cara Menjalankan

### 1. Menjalankan Backend API (FastAPI)
```bash
pip install -r requirements.txt
python3 -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```
*(Catatan: Bobot model besar `models/distilbert_saved/model.safetensors` (>100 MB) dikecualikan oleh `.gitignore`. Jalankan `python3 src/models/train_and_benchmark.py` untuk melatih ulang secara lokal jika diperlukan.)*
Akses dokumentasi Swagger API di: `http://localhost:8000/docs`

### 2. Menjalankan Dashboard UI (Next.js)
```bash
cd frontend
npm run dev
```
Buka di browser Anda: `http://localhost:3000`

### 3. Menjalankan Ulang Pipeline Scraping & Training (Opsional)
```bash
# 1. Scrape ulasan Dota 2 terbaru
python3 src/scraper/steam_scraper.py

# 2. Preprocessing & leksikon pelabelan
python3 src/nlp/preprocess.py

# 3. Training & evaluasi model komparasi
python3 src/models/train_and_benchmark.py
```

---

## 📂 Struktur Direktori Proyek

```
datamining-teambased/
├── PRD.md                         # Product Requirement Document lengkap
├── README.md                      # Dokumentasi & panduan menjalankan
├── data/
│   ├── raw/                       # Ulasan mentah dari Steam API
│   │   └── dota2_reviews_raw.json
│   └── processed/                 # Data bersih siap latih (Parquet & CSV)
│       ├── dota2_processed.parquet
│       └── dota2_processed.csv
├── models/                        # Bobot model & hasil evaluasi JSON
│   ├── benchmark_results.json
│   ├── naive_bayes_model.joblib
│   ├── tfidf_vectorizer.joblib
│   ├── bilstm_attention_model.pt
│   ├── bilstm_vocab.json
│   └── distilbert_saved/
├── src/
│   ├── scraper/steam_scraper.py   # Scraper Steam Review API
│   ├── nlp/preprocess.py          # Pembersih teks & pelabel multi-aspek
│   ├── models/train_and_benchmark.py # Script pelatihan 3 model
│   └── api/
│       ├── main.py                # FastAPI REST API endpoints
│       └── schemas.py             # Pydantic v2 data contracts
└── frontend/                      # Dashboard Next.js 16 (Calm Luxury Bento Grid)
    ├── src/app/                   # App Router (page.tsx, layout.tsx, globals.css)
    ├── src/components/dashboard/  # Bento card components
    ├── src/components/ui/         # Primitives (Card, Badge, SVG Icons)
    └── src/types/                 # Strict TypeScript contracts
```
