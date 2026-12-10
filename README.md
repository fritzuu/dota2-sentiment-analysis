# SteamGuard: Analisis Sentimen & Prediksi Review Game Dota 2 "Toxic vs Ramah Pemula"

Platform data mining dan sentiment intelligence untuk mengukur **Tingkat Ketoksikan Komunitas** (*Community Toxicity Index*) dan **Tingkat Kesulitan Adaptasi Pemula** (*Beginner Barrier Index*) pada game **Dota 2 (Steam AppID: 570)** berdasarkan ribuan ulasan Steam nyata.

---

## 🚀 Fitur Utama

1. **Scraping Terstruktur Steam Review API:**
   - Menambang ulasan Dota 2 secara otomatis via Steam Ajax Review API (`/ajaxappreviews/570`).
   - Menyimpan atribut jam bermain total (*playtime forever*), status rekomendasi (*voted up*), dan bobot ulasan.
2. **Text Preprocessing & Multi-Aspect NLP:**
   - Pembersihan formatting Steam BBCode, URL, ASCII art copypasta, filter bahasa Inggris & Indonesia (2.143 ulasan bersih), serta pencocokan leksikon berbasis *word-boundary* dan negasi.
   - Multi-dimensi: Sentimen (Positif/Negatif), Toksisitas (Civil/Toxic), dan Ramah Pemula (Welcoming/Hostile).
   - Mengungkap fenomena **"Toxic-Positive Bias"** (review diberi *Recommended*, namun isinya memperingatkan komunitas yang kejam).
3. **Benchmarking 3 Tingkat Algoritma (Class-Weighted + Validation Checkpointing):**
   - **Baseline:** Multinomial Naive Bayes (TF-IDF N-Gram 1-2).
   - **Deep Learning:** Bidirectional LSTM dengan Attention Mechanism (PyTorch MPS/CPU, *balanced class weights*).
   - **Transformer (SOTA):** Fine-tuned DistilBERT Sequence Classifier (*balanced class weights*).
   - **Soft-Voting Ensemble:** Tersedia pada endpoint `/api/v1/predict` dan Live Simulator.
4. **Editorial Telemetry Dashboard (Next.js 16 + Tailwind CSS v4):**
   - **Community Toxicity Index** & **Beginner Barrier Score (94.7 / 100)**.
   - **Playtime vs Toxic Encounter Horizon** (Novice vs Intermediate vs Advanced vs Veteran).
   - **Live Review Simulator:** Uji prediksi ulasan kustom secara langsung dengan Naive Bayes, Bi-LSTM, DistilBERT, atau Ensemble.
   - **Model Evaluation Arena:** Tabel metrik akurasi, Macro Precision/Recall/F1, latensi, dan ukuran model.

---

## 📊 Hasil Evaluasi Model (2.143 Ulasan EN & ID, Held-out Test = 429)

| Algoritma | Tipe Model | Accuracy | Macro F1 | Latensi (ms/req) | Ukuran Model |
|---|---|---|---|---|---|
| **Multinomial Naive Bayes** | Statistical Baseline | 90.44% | 0.6681 | 0.001 ms | 0.184 MB |
| **Bi-LSTM + Attention** | Deep Neural Sequence | 90.68% | 0.7847 | 0.509 ms | 2.049 MB |
| **DistilBERT** | Pretrained Transformer | **94.41%** | **0.8786** | 3.411 ms | 256.1 MB |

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

# 4. Uji signifikansi statistik (McNemar, Paired Bootstrap 2.000x, PR-AUC, MCC, Error Analysis)
python3 src/models/statistical_evaluation.py

# 5. (Opsional) Export 250 sampel blind test untuk anotasi manual & evaluasi Cohen's Kappa
python3 src/models/gold_standard.py --export
# Setelah kolom human_annotator_1, human_annotator_2, dan human_final_toxicity diisi:
python3 src/models/gold_standard.py --evaluate data/processed/gold_annotation_template_250.csv
```

---

## 📂 Struktur Direktori Proyek

```
datamining-teambased/
├── README.md                              # Dokumentasi utama & panduan menjalankan
├── requirements.txt                       # Dependensi Python backend & ML
├── data/
│   ├── raw/                               # Ulasan mentah dari Steam API (4.002 ulasan)
│   │   └── dota2_reviews_raw.json
│   └── processed/                         # Data bersih siap latih (2.143 EN & ID)
│       ├── dota2_processed.parquet
│       ├── dota2_processed.csv
│       └── gold_annotation_template_250.csv
├── models/                                # Bobot model & hasil evaluasi JSON
│   ├── benchmark_results.json
│   ├── statistical_tests.json             # Hasil McNemar, Bootstrap 2.000x, PR-AUC, MCC
│   ├── naive_bayes_model.joblib
│   ├── tfidf_vectorizer.joblib
│   ├── bilstm_attention_model.pt
│   ├── bilstm_vocab.json
│   └── distilbert_saved/
├── src/
│   ├── scraper/steam_scraper.py           # 1. Scraper Steam Review API (cursor pagination)
│   ├── nlp/preprocess.py                  # 2. Pembersih teks, filter EN/ID, negasi 2-token
│   ├── models/
│   │   ├── bilstm_arch.py                 # 3a. Arsitektur Bi-LSTM + Attention bersama
│   │   ├── train_and_benchmark.py         # 3b. Training 3 model + class weights + val split
│   │   ├── statistical_evaluation.py      # 3c. Uji McNemar, Bootstrap 2.000x, PR-AUC, MCC
│   │   └── gold_standard.py               # 3d. Export & evaluasi 250 sampel Cohen's Kappa
│   └── api/
│       ├── main.py                        # 4. FastAPI REST API + 4-engine inference
│       └── schemas.py                     # Kontrak skema Pydantic v2
├── frontend/                              # 5. Dashboard Next.js 16 (UI & Live Simulator)
│   ├── src/app/                           # App Router (page.tsx, layout.tsx, globals.css)
│   ├── src/components/dashboard/          # Header, Benchmark, LiveSimulatorCard, ProofTable
│   ├── src/components/ui/                 # Primitives (Badge, Icons)
│   └── src/types/                         # Strict TypeScript contracts
└── tests/                                 # Unit & FastAPI integration tests
    └── test_pipeline.py
```
