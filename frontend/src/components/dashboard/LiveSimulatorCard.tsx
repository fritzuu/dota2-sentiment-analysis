"use client";

import React, { useState } from "react";
import { Badge } from "@/components/ui/Badge";
import { predictReview } from "@/lib/api";
import { ModelEngine, PredictResponse } from "@/types/dashboard";

const MODEL_OPTIONS: { id: ModelEngine; label: string; hint: string }[] = [
  { id: "distilbert", label: "DistilBERT (Transformer)", hint: "Konteks & sarkasme" },
  { id: "bilstm", label: "Bi-LSTM + Attention", hint: "Urutan kata sekuensial" },
  { id: "naive_bayes", label: "Multinomial Naive Bayes", hint: "Baseline TF-IDF cepat" },
  { id: "ensemble", label: "Soft-Voting Ensemble", hint: "Rata-rata 3 model" },
];

const SAMPLE_PROMPTS: { label: string; text: string }[] = [
  {
    label: "Toxic-Positive",
    text: "Great strategy game and super fun with friends, but solo queue community is absolute cancer and full of toxic griefers.",
  },
  {
    label: "Negasi (Aman)",
    text: "Actually not toxic at all when you play co-op bots with a patient party, very fun to learn.",
  },
  {
    label: "Slang ID (Hostile Pemula)",
    text: "Jangan main sendirian kalau pemula, banyak smurf sama bocah toxic yang suka ngatain goblok di ranked.",
  },
];

export function LiveSimulatorCard() {
  const [text, setText] = useState(SAMPLE_PROMPTS[0].text);
  const [modelType, setModelType] = useState<ModelEngine>("distilbert");
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const handleAnalyze = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = text.trim();
    if (trimmed.length < 2) {
      setErrorMsg("Masukkan minimal 2 karakter teks ulasan untuk dianalisis.");
      return;
    }

    setLoading(true);
    setErrorMsg(null);
    try {
      const res = await predictReview({ text: trimmed, model_type: modelType });
      setResult(res);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Gagal terhubung ke server inferensi.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <section
      aria-label="Live Review Simulator"
      className="pt-10 border-t border-rule space-y-6"
    >
      <div className="space-y-1">
        <h3 className="font-editorial text-2xl font-normal text-ink tracking-tight">
          Simulator Uji Ulasan Langsung
        </h3>
        <p className="text-sm text-muted">
          Uji teks ulasan baru terhadap model Naive Bayes, Bi-LSTM + Attention, DistilBERT, atau gabungan Soft-Voting Ensemble secara real-time.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        {/* Input Form */}
        <form onSubmit={handleAnalyze} className="lg:col-span-7 space-y-4">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs text-muted font-sans">Contoh cepat:</span>
            {SAMPLE_PROMPTS.map((sample) => (
              <button
                key={sample.label}
                type="button"
                onClick={() => {
                  setText(sample.text);
                  setErrorMsg(null);
                }}
                className="px-2.5 py-1 rounded-[2px] text-xs font-sans bg-paper-2 hover:bg-paper-3 text-ink-2 border border-rule transition-colors cursor-pointer"
              >
                {sample.label}
              </button>
            ))}
          </div>

          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            rows={4}
            maxLength={2000}
            placeholder="Tulis atau tempel teks ulasan Steam (English / Indonesia)..."
            aria-label="Teks ulasan untuk diuji"
            className="w-full rounded-[3px] border border-rule-2 bg-paper-2 px-3.5 py-2.5 text-sm text-ink placeholder:text-muted focus:outline-none focus:border-steel"
          />

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
            {MODEL_OPTIONS.map((opt) => {
              const active = modelType === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setModelType(opt.id)}
                  className={`text-left px-3 py-2 rounded-[3px] border text-xs font-sans transition-colors cursor-pointer ${
                    active
                      ? "bg-paper-3 border-accent text-ink"
                      : "bg-paper-2 border-rule text-ink-2 hover:border-rule-2"
                  }`}
                >
                  <div className="font-semibold">{opt.label}</div>
                  <div className="text-[11px] text-muted mt-0.5">{opt.hint}</div>
                </button>
              );
            })}
          </div>

          <div className="flex items-center justify-between gap-4">
            <span className="text-xs text-muted font-mono tabular-nums">
              {text.length} / 2000 karakter
            </span>
            <button
              type="submit"
              disabled={loading}
              className="px-4 py-2 rounded-[3px] text-sm font-sans font-medium bg-accent hover:bg-accent-hover text-accent-ink transition-colors cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
            >
              {loading ? "Menganalisis..." : "Analisis Ulasan"}
            </button>
          </div>

          {errorMsg && (
            <div role="alert" className="text-xs text-accent-text border border-accent bg-accent-soft px-3 py-2 rounded-[3px]">
              {errorMsg}
            </div>
          )}
        </form>

        {/* Output Card */}
        <div className="lg:col-span-5 bg-paper-2 border border-rule-2 rounded-[3px] p-5 space-y-4">
          <div className="flex items-center justify-between pb-3 border-b border-rule">
            <span className="text-xs font-sans font-semibold text-ink">
              Hasil Inferensi Model
            </span>
            {result && (
              <span className="text-xs font-mono tabular-nums text-muted">
                {result.latency_ms.toFixed(1)} ms ({result.model_used})
              </span>
            )}
          </div>

          {!result ? (
            <p className="text-sm text-muted py-6">
              Pilih model dan klik <strong>Analisis Ulasan</strong> untuk melihat klasifikasi toksisitas, skor keyakinan, serta keramahan bagi pemula.
            </p>
          ) : (
            <dl className="divide-y divide-rule text-sm">
              <div className="py-2.5 flex items-center justify-between gap-4">
                <dt className="text-ink-2">Status Toksisitas</dt>
                <dd>
                  <Badge variant={result.is_toxic ? "danger" : "success"}>
                    {result.is_toxic ? "Toxic / Kasar" : "Civil / Aman"}
                  </Badge>
                </dd>
              </div>

              <div className="py-2.5 flex items-center justify-between gap-4">
                <dt className="text-ink-2">Confidence Score</dt>
                <dd className="font-mono tabular-nums font-semibold text-ink">
                  {(result.toxicity_confidence * 100).toFixed(2)}%
                </dd>
              </div>

              <div className="py-2.5 flex items-center justify-between gap-4">
                <dt className="text-ink-2">Ramah Pemula</dt>
                <dd>
                  <Badge
                    variant={
                      result.beginner_friendliness === "Hostile to Beginners"
                        ? "warning"
                        : result.beginner_friendliness === "Welcoming"
                        ? "success"
                        : "neutral"
                    }
                  >
                    {result.beginner_friendliness}
                  </Badge>
                </dd>
              </div>

              <div className="py-2.5 flex items-center justify-between gap-4">
                <dt className="text-ink-2">Aspek Sentimen</dt>
                <dd className="font-sans font-medium text-ink">
                  {result.sentiment_prediction}
                </dd>
              </div>

              <div className="pt-3 space-y-2">
                <dt className="text-xs text-muted">Kata Kunci Pemicu Terdeteksi</dt>
                <dd className="flex flex-wrap gap-1.5">
                  {result.detected_keywords.length > 0 ? (
                    result.detected_keywords.map((kw) => (
                      <Badge key={kw} variant="neutral">
                        {kw}
                      </Badge>
                    ))
                  ) : (
                    <span className="text-xs text-muted">Tidak ada kata pemicu eksplisit (diprediksi dari konteks model)</span>
                  )}
                </dd>
              </div>
            </dl>
          )}
        </div>
      </div>
    </section>
  );
}
