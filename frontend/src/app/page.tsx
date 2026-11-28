"use client";

import React, { useEffect, useState } from "react";
import { Header, TabMode } from "@/components/dashboard/Header";
import { KeywordsCloudCard } from "@/components/dashboard/KeywordsCloudCard";
import { LiveReviewSimulator } from "@/components/dashboard/LiveReviewSimulator";
import { ModelBenchmarkCard } from "@/components/dashboard/ModelBenchmarkCard";
import { PlaytimeBreakdownCard } from "@/components/dashboard/PlaytimeBreakdownCard";
import { ReviewProofTable } from "@/components/dashboard/ReviewProofTable";
import { ExternalLink, SteamThumbsDown, SteamThumbsUp } from "@/components/ui/Icons";
import {
  FALLBACK_BENCHMARK,
  FALLBACK_OVERVIEW,
  fetchBenchmarks,
  fetchOverview,
} from "@/lib/api";
import { BenchmarkResponse, Dota2CommunityOverview } from "@/types/dashboard";

export default function DashboardPage() {
  const [overview, setOverview] = useState<Dota2CommunityOverview>(FALLBACK_OVERVIEW);
  const [benchmarks, setBenchmarks] = useState<BenchmarkResponse>(FALLBACK_BENCHMARK);
  const [activeTab, setActiveTab] = useState<TabMode>("telemetry");
  const [isRefreshing, setIsRefreshing] = useState(false);

  const loadData = async () => {
    setIsRefreshing(true);
    try {
      const [ovData, bmData] = await Promise.all([fetchOverview(), fetchBenchmarks()]);
      setOverview(ovData);
      setBenchmarks(bmData);
    } catch (err) {
      console.error("Error refreshing dashboard data:", err);
    } finally {
      setIsRefreshing(false);
    }
  };

  useEffect(() => {
    let isMounted = true;
    const init = async () => {
      try {
        const [ovData, bmData] = await Promise.all([fetchOverview(), fetchBenchmarks()]);
        if (isMounted) {
          setOverview(ovData);
          setBenchmarks(bmData);
        }
      } catch (err) {
        console.error("Error fetching dashboard data:", err);
      }
    };
    void init();
    return () => {
      isMounted = false;
    };
  }, []);

  return (
    <div className="min-h-screen bg-paper text-ink antialiased flex flex-col">
      {/* Persistent Sticky Masthead & Editorial Hero Opening */}
      <Header
        activeTab={activeTab}
        onTabChange={setActiveTab}
        overview={overview}
        onRefresh={loadData}
        isRefreshing={isRefreshing}
      />

      <main className="flex-1 max-w-6xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-10 sm:py-14 space-y-16">
        {/* VIEW 1: EDITORIAL FINDINGS & STEAM EVIDENCE REPORT */}
        {activeTab === "telemetry" && (
          <div className="space-y-16">
            {/* Band 1: Narrative Analysis beside Verbatim Steam Evidence */}
            <section aria-label="Temuan Utama dan Kutipan Pemain" className="grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-12">
              <div className="lg:col-span-5 space-y-5">
                <h2 className="font-editorial text-2xl sm:text-3xl font-normal leading-tight tracking-tight text-ink">
                  Mengapa rating positif tetap menyulitkan pemain baru
                </h2>
                <p className="text-sm sm:text-base text-ink-2 leading-relaxed">
                  {overview.layman_verdict}
                </p>
                <p className="text-sm text-ink-2 leading-relaxed">
                  Setiap pertandingan berlangsung 40 hingga 60 menit dan menuntut koordinasi ketat lima orang. Ketika satu pemain baru masih mempelajari peta atau item, kesalahan kecil dapat mengorbankan hampir satu jam permainan empat rekannya, yang kerap memicu amarah seketika di obrolan suara dan teks.
                </p>
                <div className="pt-2 border-t border-rule text-xs sm:text-sm text-muted leading-relaxed">
                  <strong className="text-ink font-medium">Rekomendasi praktis:</strong>{" "}
                  {overview.layman_recommendation}
                </div>
              </div>

              {/* Right 7 Columns: Verbatim Contrasting Excerpts */}
              <div className="lg:col-span-7 space-y-4">
                <div className="flex items-baseline justify-between pb-2.5 border-b-2 border-rule-2">
                  <h3 className="font-sans text-sm font-semibold text-ink">
                    Suara Asli Pemain di Steam
                  </h3>
                  <button
                    type="button"
                    onClick={() => setActiveTab("reviews")}
                    className="text-xs font-sans font-medium text-steel hover:underline underline-offset-4 cursor-pointer"
                  >
                    Lihat semua {overview.total_reviews_analyzed.toLocaleString()} ulasan
                  </button>
                </div>

                <div className="divide-y divide-rule">
                  {overview.contrasting_samples.map((sample, idx) => (
                    <article key={idx} className="py-5 first:pt-3 last:pb-2 space-y-2.5">
                      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                        <span className="font-sans font-semibold text-ink">
                          {sample.aspect}
                        </span>
                        <div className="flex items-center gap-3 text-muted text-xs">
                          <span className="tabular-nums">
                            <span className="font-mono">{sample.playtime_hours.toLocaleString()}</span> jam main
                          </span>
                          <span className="inline-flex items-center gap-1 text-xs font-sans">
                            {sample.voted_up ? (
                              <>
                                <SteamThumbsUp className="w-3.5 h-3.5 text-steel" aria-hidden="true" />
                                <span className="text-steel">Direkomendasikan</span>
                              </>
                            ) : (
                              <>
                                <SteamThumbsDown className="w-3.5 h-3.5 text-accent-text" aria-hidden="true" />
                                <span className="text-accent-text">Tidak Direkomendasikan</span>
                              </>
                            )}
                          </span>
                        </div>
                      </div>
                      <blockquote className="font-editorial italic text-base sm:text-lg text-ink-2 leading-relaxed">
                        &ldquo;{sample.text}&rdquo;
                      </blockquote>
                      {sample.review_url && (
                        <div className="flex flex-wrap items-center gap-2 text-xs text-muted font-sans">
                          {sample.author_name && <span>Penulis: {sample.author_name}</span>}
                          <a
                            href={sample.review_url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="inline-flex items-center gap-1 text-steel hover:underline underline-offset-4"
                          >
                            <span>Lihat bukti asli di Steam</span>
                            <ExternalLink className="w-3 h-3" aria-hidden="true" />
                          </a>
                        </div>
                      )}
                    </article>
                  ))}
                </div>
              </div>
            </section>

            {/* Band 2: Tabular Playtime Data & Trigger Lexicon */}
            <section
              aria-label="Distribusi Jam Bermain dan Kata Kunci"
              className="pt-12 border-t border-rule grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-12"
            >
              <div className="lg:col-span-7">
                <PlaytimeBreakdownCard tiers={overview.playtime_breakdown} />
              </div>
              <div className="lg:col-span-5">
                <KeywordsCloudCard keywords={overview.top_keywords} />
              </div>
            </section>

            {/* Band 3: Ruled 3-Step Onboarding Guide */}
            <section aria-label="Panduan Pemula" className="pt-12 border-t border-rule space-y-6">
              <div className="max-w-2xl space-y-1">
                <h2 className="font-editorial text-2xl sm:text-3xl font-normal tracking-tight text-ink">
                  Tiga langkah aman untuk 50 jam pertama
                </h2>
                <p className="text-sm text-muted">
                  Ringkasan pola adaptasi dari ratusan ulasan pemain berpengalaman yang berhasil melewati fase awal.
                </p>
              </div>

              <ol className="grid grid-cols-1 md:grid-cols-3 divide-y md:divide-y-0 md:divide-x divide-rule border-y border-rule">
                <li className="py-6 md:py-7 md:pr-7 space-y-2">
                  <span className="font-editorial text-3xl text-muted block tabular-nums">01</span>
                  <h3 className="text-base font-semibold text-ink font-sans">
                    Mulai dengan Bot Co-op
                  </h3>
                  <p className="text-sm text-ink-2 leading-relaxed">
                    Jangan langsung menekan tombol antrean PvP publik. Biasakan kontrol kamera, minimap, dan belanja item bersama bot sekutu.
                  </p>
                </li>

                <li className="py-6 md:py-7 md:px-7 space-y-2">
                  <span className="font-editorial text-3xl text-muted block tabular-nums">02</span>
                  <h3 className="text-base font-semibold text-ink font-sans">
                    Matikan Obrolan Asing
                  </h3>
                  <p className="text-sm text-ink-2 leading-relaxed">
                    Buka menu pengaturan Social dan aktifkan pembatasan pesan agar fokus tidak terganggu oleh makian rekan satu tim saat belajar mekanik dasar.
                  </p>
                </li>

                <li className="py-6 md:py-7 md:pl-7 space-y-2">
                  <span className="font-editorial text-3xl text-muted block tabular-nums">03</span>
                  <h3 className="text-base font-semibold text-ink font-sans">
                    Batasi 2 atau 3 Hero Sederhana
                  </h3>
                  <p className="text-sm text-ink-2 leading-relaxed">
                    Fokus pada peran Support atau hero bermekanik lugas sambil mengajak rekan yang sabar mengarahkan alur permainan di obrolan suara terpisah.
                  </p>
                </li>
              </ol>
            </section>
          </div>
        )}

        {/* VIEW 2: FULL REVIEW CORPUS ARCHIVE */}
        {activeTab === "reviews" && <ReviewProofTable />}

        {/* VIEW 3: LIVE SENTIMENT SIMULATOR */}
        {activeTab === "simulator" && <LiveReviewSimulator />}

        {/* VIEW 4: MODEL BENCHMARKS & GLOSSARY */}
        {activeTab === "benchmarks" && (
          <div className="space-y-12">
            <ModelBenchmarkCard data={benchmarks} />

            <section className="pt-10 border-t border-rule space-y-6" aria-label="Kamus Istilah">
              <div>
                <h3 className="font-editorial text-2xl font-normal text-ink tracking-tight">
                  Kamus singkat istilah komunitas &amp; riset
                </h3>
                <p className="text-sm text-muted mt-1">
                  Penjelasan sederhana istilah yang sering muncul dalam ulasan maupun laporan ini.
                </p>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-3 gap-8 pt-2 border-t border-rule text-sm">
                <div className="pt-4 space-y-1.5">
                  <h4 className="font-semibold text-ink font-sans">Smurf (Akun Penyamaran)</h4>
                  <p className="text-ink-2 leading-relaxed">
                    Pemain berperingkat tinggi yang sengaja membuat akun baru demi melawan pemula di bracket terendah, menyebabkan kekalahan sepihak.
                  </p>
                </div>

                <div className="pt-4 space-y-1.5">
                  <h4 className="font-semibold text-ink font-sans">Toxic-Positive</h4>
                  <p className="text-ink-2 leading-relaxed">
                    Pemberi ulasan mencentang jempol naik karena desain permainannya bagus, tetapi isi ulasannya penuh kecaman terhadap perilaku komunitasnya.
                  </p>
                </div>

                <div className="pt-4 space-y-1.5">
                  <h4 className="font-semibold text-ink font-sans">Mengapa 3 Algoritma Diuji?</h4>
                  <p className="text-ink-2 leading-relaxed">
                    Untuk membandingkan model hitung kata super cepat (Naive Bayes), pembaca urutan kalimat (Bi-LSTM), dan pemaham konteks sarkasme (DistilBERT).
                  </p>
                </div>
              </div>
            </section>
          </div>
        )}
      </main>

      {/* Editorial Colophon Footer */}
      <footer className="border-t border-rule bg-paper-2/50">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 py-6 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 text-xs text-muted font-sans">
          <div>
            SteamGuard Telemetry Lab: Audit Komunitas Dota 2 (AppID 570),{" "}
            <span className="font-mono tabular-nums text-ink-2">
              {overview.total_reviews_analyzed.toLocaleString()}
            </span>{" "}
            sampel ulasan terverifikasi.
          </div>
          <div className="text-muted">
            Pipeline: FastAPI, PyTorch DistilBERT, Bi-LSTM, Multinomial Naive Bayes
          </div>
        </div>
      </footer>
    </div>
  );
}
