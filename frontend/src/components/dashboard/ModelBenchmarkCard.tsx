import React from "react";
import { BenchmarkResponse } from "@/types/dashboard";

interface ModelBenchmarkCardProps {
  data: BenchmarkResponse;
  totalReviews: number;
}

export function ModelBenchmarkCard({ data, totalReviews }: ModelBenchmarkCardProps) {
  const models = Object.entries(data.benchmark);
  const maxF1 = Math.max(...models.map(([, m]) => m.macro_f1), 0);
  const nb = data.benchmark.naive_bayes;
  const bilstm = data.benchmark.bilstm;
  const distilbert = data.benchmark.distilbert;

  return (
    <div className="space-y-8">
      {/* Header Bar */}
      <div className="flex flex-col md:flex-row md:items-end justify-between pb-6 border-b-2 border-rule-2 gap-4">
        <div className="space-y-1">
          <h2 className="font-editorial text-2xl sm:text-3xl font-normal text-ink tracking-tight">
            Evaluasi Tiga Algoritma Klasifikasi Teks
          </h2>
          <p className="text-sm text-muted">
            Hasil pengujian pada{" "}
            <span className="font-mono tabular-nums text-ink-2">{totalReviews.toLocaleString()}</span>{" "}
            ulasan Steam (EN &amp; ID) untuk membandingkan ketelitian deteksi kata kasar, sarkasme, serta kecepatan inferensi server.
          </p>
        </div>
      </div>

      {/* Ruled Academic Benchmark Table */}
      <div className="overflow-x-auto">
        <table className="w-full text-left text-sm font-sans min-w-[680px] border-collapse">
          <thead>
            <tr className="border-b-2 border-rule-2 text-muted text-xs">
              <th className="pb-3 pr-4 font-medium">Algoritma</th>
              <th className="pb-3 px-3 font-medium text-right">Akurasi</th>
              <th className="pb-3 px-3 font-medium text-right">Presisi</th>
              <th className="pb-3 px-3 font-medium text-right">Recall</th>
              <th className="pb-3 px-3 font-medium text-right text-ink">Macro F1</th>
              <th className="pb-3 px-3 font-medium text-right">Latensi</th>
              <th className="pb-3 pl-3 font-medium text-right">Ukuran Model</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-rule">
            {models.map(([key, m]) => {
              const isBestF1 = m.macro_f1 === maxF1 && maxF1 > 0;
              const isFastest = m.latency_ms_per_sample < 0.1;

              return (
                <tr key={key} className="hover:bg-paper-2 transition-colors">
                  <td className="py-4 pr-4">
                    <div className="font-semibold text-ink">{m.model_name}</div>
                    <div className="text-xs text-muted mt-0.5">{m.model_type}</div>
                  </td>
                  <td className="py-4 px-3 font-mono tabular-nums text-right text-ink-2">
                    {(m.accuracy * 100).toFixed(2)}%
                  </td>
                  <td className="py-4 px-3 font-mono tabular-nums text-right text-ink-2">
                    {(m.macro_precision * 100).toFixed(2)}%
                  </td>
                  <td className="py-4 px-3 font-mono tabular-nums text-right text-ink-2">
                    {(m.macro_recall * 100).toFixed(2)}%
                  </td>
                  <td className="py-4 px-3 font-mono tabular-nums text-right font-semibold">
                    <span className={isBestF1 ? "text-sage" : "text-ink"}>
                      {m.macro_f1.toFixed(4)}
                    </span>
                  </td>
                  <td className="py-4 px-3 text-right text-ink-2 font-sans">
                    <span className={`font-mono tabular-nums ${isFastest ? "text-steel font-medium" : ""}`}>
                      {m.latency_ms_per_sample.toFixed(2)}
                    </span>{" "}
                    ms
                  </td>
                  <td className="py-4 pl-3 text-right text-muted font-sans">
                    <span className="font-mono tabular-nums">{m.model_size_mb}</span> MB
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* Plain Language Tradeoff Notes */}
      <div className="grid grid-cols-1 md:grid-cols-3 divide-y md:divide-y-0 md:divide-x divide-rule border-y border-rule text-sm font-sans">
        <div className="py-5 md:pr-6 space-y-1.5">
          <strong className="text-ink block font-semibold">
            1. Multinomial Naive Bayes
          </strong>
          <p className="text-ink-2 leading-relaxed">
            Berjalan hampir seketika (
            <span className="font-mono tabular-nums">
              {nb ? nb.latency_ms_per_sample.toFixed(3) : "0.01"} ms
            </span>
            ,{" "}
            <span className="font-mono tabular-nums">{nb ? nb.model_size_mb : "0.2"} MB</span>
            ), tetapi hanya menghitung frekuensi kata terpisah sehingga mudah terkecoh oleh negasi seperti{" "}
            <em>&ldquo;tidak toksik&rdquo;</em> atau sarkasme gamer.
          </p>
        </div>

        <div className="py-5 md:px-6 space-y-1.5">
          <strong className="text-ink block font-semibold">
            2. Bi-LSTM + Attention
          </strong>
          <p className="text-ink-2 leading-relaxed">
            Membaca urutan kata dua arah dengan bobot kelas seimbang. Akurasi mencapai{" "}
            <span className="font-mono tabular-nums">
              {bilstm ? (bilstm.accuracy * 100).toFixed(2) : "93.0"}%
            </span>{" "}
            (Macro F1{" "}
            <span className="font-mono tabular-nums">{bilstm ? bilstm.macro_f1.toFixed(4) : "0.82"}</span>
            ) dengan artefak ringkas{" "}
            <span className="font-mono tabular-nums">{bilstm ? bilstm.model_size_mb : "2.7"} MB</span>.
          </p>
        </div>

        <div className="py-5 md:pl-6 space-y-1.5">
          <strong className="text-ink block font-semibold">
            3. Fine-Tuned DistilBERT
          </strong>
          <p className="text-ink-2 leading-relaxed">
            Menangkap konteks kalimat dan paradoks sentimen (Akurasi{" "}
            <span className="font-mono tabular-nums">
              {distilbert ? (distilbert.accuracy * 100).toFixed(2) : "94.7"}%
            </span>
            , Macro F1{" "}
            <span className="font-mono tabular-nums">{distilbert ? distilbert.macro_f1.toFixed(4) : "0.87"}</span>
            ) dengan konsekuensi ukuran artefak{" "}
            <span className="font-mono tabular-nums">{distilbert ? distilbert.model_size_mb : "255.4"} MB</span>.
          </p>
        </div>
      </div>
    </div>
  );
}
