"use client";

import React, { useState } from "react";
import { Badge } from "@/components/ui/Badge";
import { predictReview } from "@/lib/api";
import { PredictResponse } from "@/types/dashboard";

const PRESET_REVIEWS = [
  "Komunitasnya parah banget, baru coba main 2 match langsung dimaki-maki disuruh uninstall sama mati aja.",
  "Game yang sangat seru dan strategis. Kuncinya main bareng teman Discord dan mute chat publik, dijamin nagih.",
  "Dota 2 memang susah buat pemula, tapi kalau sabar latihan lawan bot dulu pasti bisa paham mekaniknya.",
  "Game sampah isinya smurf sama bocah toxic ga ada ampun buat yang lagi belajar.",
];

export function LiveReviewSimulator() {
  const [inputText, setInputText] = useState(PRESET_REVIEWS[0]);
  const [modelType, setModelType] = useState<"naive_bayes" | "bilstm" | "distilbert">("distilbert");
  const [loading, setLoading] = useState(false);
  const [loadingAll, setLoadingAll] = useState(false);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [arenaResults, setArenaResults] = useState<{
    nb?: PredictResponse;
    lstm?: PredictResponse;
    bert?: PredictResponse;
  } | null>(null);

  const handlePredictSingle = async () => {
    if (!inputText.trim()) return;
    setLoading(true);
    try {
      const res = await predictReview({ text: inputText, model_type: modelType });
      setResult(res);
    } catch (err) {
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const handlePredictAll = async () => {
    if (!inputText.trim()) return;
    setLoadingAll(true);
    try {
      const [nb, lstm, bert] = await Promise.all([
        predictReview({ text: inputText, model_type: "naive_bayes" }),
        predictReview({ text: inputText, model_type: "bilstm" }),
        predictReview({ text: inputText, model_type: "distilbert" }),
      ]);
      setArenaResults({ nb, lstm, bert });
      setResult(bert);
    } catch (err) {
      console.error(err);
    } finally {
      setLoadingAll(false);
    }
  };

  return (
    <div className="space-y-8">
      {/* Header Bar */}
      <div className="flex flex-col md:flex-row md:items-end justify-between pb-6 border-b-2 border-rule-2 gap-4">
        <div className="space-y-1">
          <h2 className="font-editorial text-2xl sm:text-3xl font-normal text-ink tracking-tight">
            Inspektor Sentimen &amp; Deteksi Toksisitas Langsung
          </h2>
          <p className="text-sm text-muted">
            Uji bagaimana tiga model klasifikasi bahasa membaca nuansa kasar, sindiran, atau keramahan pemula dalam satu kalimat.
          </p>
        </div>

        {/* Model Selector Tabs */}
        <div className="flex flex-wrap items-center gap-1.5 font-sans text-xs">
          {(["naive_bayes", "bilstm", "distilbert"] as const).map((m) => (
            <button
              key={m}
              type="button"
              onClick={() => setModelType(m)}
              className={`px-3 py-1.5 rounded-[3px] border transition-colors cursor-pointer active:translate-y-[1px] ${
                modelType === m
                  ? "bg-ink text-paper border-ink font-semibold"
                  : "bg-paper-2 text-ink-2 border-rule hover:border-rule-2"
              }`}
            >
              {m === "naive_bayes" ? "Naive Bayes" : m === "bilstm" ? "Bi-LSTM" : "DistilBERT"}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 lg:gap-12">
        {/* Left Column: Input Composer */}
        <div className="lg:col-span-6 space-y-5">
          <div>
            <label
              htmlFor="review-simulator-input"
              className="text-xs font-medium text-ink-2 block mb-2 font-sans"
            >
              Teks ulasan atau komentar obrolan game:
            </label>
            <textarea
              id="review-simulator-input"
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              rows={5}
              autoComplete="off"
              spellCheck={false}
              className="w-full rounded-[3px] bg-paper-2 border border-rule-2 p-4 text-sm text-ink placeholder:text-muted focus:border-accent transition-colors font-sans leading-relaxed"
              placeholder="Contoh: Game ini seru banget tapi pemainnya galak-galak..."
            />
          </div>

          <div className="space-y-2">
            <span className="text-xs text-muted block font-sans">
              Sampel uji cepat:
            </span>
            <div className="flex flex-wrap gap-2">
              {PRESET_REVIEWS.map((sample, idx) => (
                <button
                  key={idx}
                  type="button"
                  onClick={() => setInputText(sample)}
                  className="px-2.5 py-1 rounded-[3px] text-xs font-sans bg-paper-2 hover:bg-paper-3 text-ink-2 border border-rule transition-colors cursor-pointer active:translate-y-[1px]"
                >
                  Sampel {idx + 1}
                </button>
              ))}
            </div>
          </div>

          <div className="pt-1 flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={handlePredictSingle}
              disabled={loading || loadingAll}
              className="px-4 py-2.5 rounded-[3px] text-sm font-medium font-sans bg-accent hover:bg-accent-hover text-accent-ink transition-colors cursor-pointer active:translate-y-[1px] disabled:opacity-50 disabled:cursor-not-allowed"
            >
              {loading
                ? "Menganalisis…"
                : `Analisis via ${modelType === "naive_bayes" ? "Naive Bayes" : modelType === "bilstm" ? "Bi-LSTM" : "DistilBERT"}`}
            </button>

            <button
              type="button"
              onClick={handlePredictAll}
              disabled={loading || loadingAll}
              className="px-4 py-2.5 rounded-[3px] text-sm font-medium font-sans bg-paper-2 hover:bg-paper-3 text-ink border border-rule-2 transition-colors cursor-pointer active:translate-y-[1px] disabled:opacity-50 disabled:cursor-not-allowed"
            >
              {loadingAll ? "Menguji 3 Model…" : "Bandingkan 3 Model Sekaligus"}
            </button>
          </div>
        </div>

        {/* Right Column: Structured Diagnostic Readout */}
        <div className="lg:col-span-6 space-y-6">
          <div className="flex items-baseline justify-between pb-2.5 border-b-2 border-rule-2">
            <span className="text-sm font-sans font-semibold text-ink">
              Hasil Klasifikasi Sistem
            </span>
            {result && (
              <span className="text-xs font-mono tabular-nums text-muted">
                {result.latency_ms.toFixed(1)} ms ({result.model_used})
              </span>
            )}
          </div>

          {arenaResults && (
            <div className="space-y-2">
              <span className="text-xs font-sans text-muted block">
                Komparasi 3 model secara paralel:
              </span>
              <div className="overflow-x-auto border border-rule bg-paper-2">
                <table className="w-full text-left text-xs font-sans border-collapse">
                  <thead>
                    <tr className="border-b border-rule text-muted">
                      <th className="py-2 px-3 font-medium">Model</th>
                      <th className="py-2 px-3 font-medium">Status</th>
                      <th className="py-2 px-3 font-medium text-right">Keyakinan</th>
                      <th className="py-2 px-3 font-medium text-right">Latensi</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-rule">
                    <tr>
                      <td className="py-2.5 px-3 font-medium text-ink">Naive Bayes</td>
                      <td className="py-2.5 px-3">
                        <Badge variant={arenaResults.nb?.is_toxic ? "danger" : "success"}>
                          {arenaResults.nb?.is_toxic ? "Toksik" : "Sopan"}
                        </Badge>
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums text-ink-2">
                        {((arenaResults.nb?.toxicity_confidence || 0) * 100).toFixed(1)}%
                      </td>
                      <td className="py-2.5 px-3 text-right text-muted font-sans">
                        <span className="font-mono tabular-nums">{arenaResults.nb?.latency_ms.toFixed(2)}</span> ms
                      </td>
                    </tr>
                    <tr>
                      <td className="py-2.5 px-3 font-medium text-ink">Bi-LSTM</td>
                      <td className="py-2.5 px-3">
                        <Badge variant={arenaResults.lstm?.is_toxic ? "danger" : "success"}>
                          {arenaResults.lstm?.is_toxic ? "Toksik" : "Sopan"}
                        </Badge>
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums text-ink-2">
                        {((arenaResults.lstm?.toxicity_confidence || 0) * 100).toFixed(1)}%
                      </td>
                      <td className="py-2.5 px-3 text-right text-muted font-sans">
                        <span className="font-mono tabular-nums">{arenaResults.lstm?.latency_ms.toFixed(2)}</span> ms
                      </td>
                    </tr>
                    <tr className="bg-paper-3/60">
                      <td className="py-2.5 px-3 font-semibold text-ink">DistilBERT</td>
                      <td className="py-2.5 px-3">
                        <Badge variant={arenaResults.bert?.is_toxic ? "danger" : "success"}>
                          {arenaResults.bert?.is_toxic ? "Toksik" : "Sopan"}
                        </Badge>
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums text-ink font-semibold">
                        {((arenaResults.bert?.toxicity_confidence || 0) * 100).toFixed(1)}%
                      </td>
                      <td className="py-2.5 px-3 text-right text-muted font-sans">
                        <span className="font-mono tabular-nums">{arenaResults.bert?.latency_ms.toFixed(2)}</span> ms
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {result ? (
            <dl className="divide-y divide-rule text-sm font-sans border-b border-rule">
              <div className="py-3 flex items-center justify-between gap-4">
                <dt className="text-ink-2">Klasifikasi Toksisitas</dt>
                <dd>
                  <Badge variant={result.is_toxic ? "danger" : "success"}>
                    {result.is_toxic ? "Terdeteksi Kasar / Toksik" : "Bahasa Sopan / Bersahabat"}
                  </Badge>
                </dd>
              </div>

              <div className="py-3 flex items-center justify-between gap-4">
                <dt className="text-ink-2">Skor Kepercayaan Model</dt>
                <dd className="font-mono tabular-nums font-semibold text-ink">
                  {(result.toxicity_confidence * 100).toFixed(1)}%
                </dd>
              </div>

              <div className="py-3 flex items-center justify-between gap-4">
                <dt className="text-ink-2">Sikap Terhadap Pemula</dt>
                <dd>
                  <Badge
                    variant={
                      result.beginner_friendliness === "Hostile to Beginners"
                        ? "warning"
                        : result.beginner_friendliness === "Welcoming"
                        ? "steam"
                        : "neutral"
                    }
                  >
                    {result.beginner_friendliness === "Hostile to Beginners"
                      ? "Menolak / Mengintimidasi Pemula"
                      : result.beginner_friendliness === "Welcoming"
                      ? "Ramah Membimbing Pemula"
                      : "Netral"}
                  </Badge>
                </dd>
              </div>

              <div className="py-3 flex items-center justify-between gap-4">
                <dt className="text-ink-2">Kategori Sentimen</dt>
                <dd className="text-steel font-medium">
                  {result.sentiment_prediction === "Positive"
                    ? "Pujian Positif"
                    : result.sentiment_prediction === "Toxic Positive"
                    ? "Suka Gamenya, Mengeluh Komunitas"
                    : result.sentiment_prediction === "Toxic Negative"
                    ? "Negatif & Bermuatan Kasar"
                    : "Kritik Membangun"}
                </dd>
              </div>

              {result.detected_keywords.length > 0 && (
                <div className="py-3 space-y-2">
                  <dt className="text-xs text-muted">Kata Kunci Pemicu:</dt>
                  <dd className="flex flex-wrap gap-1.5">
                    {result.detected_keywords.map((kw, i) => (
                      <code
                        key={i}
                        className="px-2 py-0.5 rounded-[2px] text-xs font-mono bg-accent-soft text-accent-ink border border-accent"
                      >
                        {kw}
                      </code>
                    ))}
                  </dd>
                </div>
              )}
            </dl>
          ) : !arenaResults ? (
            <div className="py-12 px-4 text-center text-sm text-muted bg-paper-2 border border-rule">
              Tekan tombol analisis untuk melihat skor deteksi dan perbandingan performa model.
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
}
