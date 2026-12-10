import React from "react";
import { Download, RefreshCw } from "@/components/ui/Icons";
import { Dota2CommunityOverview } from "@/types/dashboard";

export type TabMode = "telemetry" | "reviews" | "benchmarks";

interface HeaderProps {
  activeTab: TabMode;
  onTabChange: (tab: TabMode) => void;
  overview: Dota2CommunityOverview;
  onRefresh: () => void;
  isRefreshing?: boolean;
}

const getNavItems = (totalReviews: number): { id: TabMode; label: string }[] => [
  { id: "telemetry", label: "Ringkasan Laporan" },
  { id: "reviews", label: `Korpus ${totalReviews.toLocaleString()} Ulasan` },
  { id: "benchmarks", label: "Benchmark & Simulator" },
];

export function Header({
  activeTab,
  onTabChange,
  overview,
  onRefresh,
  isRefreshing = false,
}: HeaderProps) {
  const navItems = getNavItems(overview.total_reviews_analyzed);
  return (
    <>
      {/* Edge-to-Edge Sticky Masthead Navigation */}
      <nav
        aria-label="Navigasi utama"
        className="sticky top-0 z-40 border-b border-rule bg-paper/95 backdrop-blur-sm"
      >
        <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="flex items-center justify-between gap-4 h-14 sm:h-16">
            {/* Wordmark */}
            <button
              type="button"
              onClick={() => onTabChange("telemetry")}
              className="flex items-baseline gap-2.5 text-left cursor-pointer shrink-0 active:translate-y-[1px]"
            >
              <span className="font-editorial text-lg sm:text-xl font-semibold tracking-tight text-ink">
                SteamGuard
              </span>
              <span className="hidden sm:inline text-xs text-muted">
                Dota 2 Audit
              </span>
            </button>

            {/* Primary Navigation Links (Desktop) */}
            <div className="hidden md:flex items-center gap-6 lg:gap-8 h-full">
              {navItems.map((item) => {
                const isActive = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => onTabChange(item.id)}
                    aria-current={isActive ? "page" : undefined}
                    className={`h-full inline-flex items-center text-sm font-sans font-medium border-b-2 whitespace-nowrap transition-colors cursor-pointer active:translate-y-[1px] ${
                      isActive
                        ? "border-accent text-ink"
                        : "border-transparent text-muted hover:text-ink-2"
                    }`}
                  >
                    {item.label}
                  </button>
                );
              })}
            </div>

            {/* Dataset Download & Sync Controls */}
            <div className="flex items-center gap-2 shrink-0">
              <a
                href="/api/v1/dota2/download/csv"
                download="dota2_community_reviews.csv"
                aria-label="Unduh dataset ulasan format CSV"
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-[3px] text-xs font-sans font-medium bg-paper-2 hover:bg-paper-3 text-ink border border-rule-2 transition-colors whitespace-nowrap active:translate-y-[1px]"
              >
                <Download className="w-3.5 h-3.5 text-sage" aria-hidden="true" />
                <span>CSV</span>
              </a>

              <a
                href="/api/v1/dota2/download/parquet"
                download="dota2_community_reviews.parquet"
                aria-label="Unduh dataset ulasan format Parquet"
                className="hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-[3px] text-xs font-sans font-medium bg-paper-2 hover:bg-paper-3 text-ink-2 border border-rule transition-colors whitespace-nowrap active:translate-y-[1px]"
              >
                <span>Parquet</span>
              </a>

              <button
                type="button"
                onClick={onRefresh}
                disabled={isRefreshing}
                aria-label="Perbarui data ulasan dan telemetri"
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-[3px] text-xs font-sans font-medium bg-paper-2 hover:bg-paper-3 text-ink-2 border border-rule transition-colors cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed active:translate-y-[1px]"
              >
                <RefreshCw
                  className={`w-3.5 h-3.5 ${isRefreshing ? "motion-safe:animate-spin" : ""}`}
                  aria-hidden="true"
                />
                <span className="hidden sm:inline">
                  {isRefreshing ? "Menyegarkan…" : "Segarkan"}
                </span>
              </button>
            </div>
          </div>

          {/* Mobile Navigation Rail (Horizontal Scroll, Touch-Friendly) */}
          <div className="flex md:hidden items-center gap-5 overflow-x-auto pb-0 border-t border-rule -mx-4 px-4">
            {navItems.map((item) => {
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => onTabChange(item.id)}
                  aria-current={isActive ? "page" : undefined}
                  className={`py-2.5 text-xs font-sans font-medium border-b-2 whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
                    isActive
                      ? "border-accent text-ink"
                      : "border-transparent text-muted hover:text-ink-2"
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </div>
        </div>
      </nav>

      {/* Editorial Atmospheric Opening Band */}
      <header className="relative border-b border-rule overflow-hidden bg-paper">
        {/* Dota 2 Official Hero Backdrop seamlessly dissolved into Basalt ground */}
        <div className="absolute inset-0 z-0 opacity-20 pointer-events-none select-none">
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img
            src="https://shared.fastly.steamstatic.com/store_item_assets/steam/apps/570/library_hero.jpg"
            alt=""
            className="w-full h-full object-cover object-right saturate-50 contrast-110"
          />
          <div className="absolute inset-0 bg-gradient-to-r from-paper via-paper/90 to-paper/50" />
          <div className="absolute inset-0 bg-gradient-to-t from-paper via-transparent to-paper/60" />
        </div>

        <div className="relative z-10 max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 py-8 sm:py-12">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 lg:gap-12 items-end">
            {/* Left 7 Columns: Editorial Thesis & Provenance */}
            <div className="lg:col-span-7 space-y-5">
              <div className="flex items-center gap-3 text-xs text-muted font-sans">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src="https://shared.fastly.steamstatic.com/store_item_assets/steam/apps/570/logo.png"
                  alt="Dota 2"
                  className="h-6 sm:h-7 w-auto object-contain opacity-90"
                />
                <span className="h-3.5 w-px bg-rule-2" aria-hidden="true" />
                <span>Steam AppID 570, Korpus Ulasan Publik</span>
              </div>

              <h1 className="font-editorial text-3xl sm:text-4xl lg:text-[2.85rem] font-normal leading-[1.08] tracking-[-0.02em] text-ink max-w-[20ch]">
                Game strategi populer, lingkungan yang keras bagi pemula.
              </h1>

              <p className="text-sm sm:text-base text-ink-2 leading-relaxed max-w-[58ch]">
                Audit teks atas{" "}
                <span className="font-mono tabular-nums text-ink">
                  {overview.total_reviews_analyzed.toLocaleString()}
                </span>{" "}
                ulasan pemain Steam menunjukkan kesenjangan tajam: tiga dari empat
                pemain memberi jempol suka, tetapi banyak ulasan memperingatkan
                perilaku kasar dan akun penyamar di antrean pemula.
              </p>

              <div className="flex flex-wrap items-center gap-3 pt-1">
                <button
                  type="button"
                  onClick={() => onTabChange("reviews")}
                  className="px-4 py-2.5 rounded-[3px] text-sm font-sans font-medium whitespace-nowrap bg-accent hover:bg-accent-hover text-accent-ink transition-colors cursor-pointer active:translate-y-[1px]"
                >
                  Buka {overview.total_reviews_analyzed.toLocaleString()} Ulasan
                </button>
                <a
                  href="/api/v1/dota2/download/csv"
                  download="dota2_community_reviews.csv"
                  className="inline-flex items-center gap-2 px-4 py-2.5 rounded-[3px] text-sm font-sans font-medium bg-paper-2 hover:bg-paper-3 text-ink-2 border border-rule-2 transition-colors active:translate-y-[1px]"
                >
                  <Download className="w-4 h-4 text-sage" aria-hidden="true" />
                  <span>Unduh Dataset (.csv)</span>
                </a>
              </div>
            </div>

            {/* Right 5 Columns: Ruled Summary Box-Score (No glowing cards) */}
            <div className="lg:col-span-5 bg-paper-2/90 border-y-2 border-rule-2 px-5 py-4">
              <div className="flex items-baseline justify-between pb-3 border-b border-rule">
                <span className="text-xs font-sans font-semibold text-ink">
                  Ikhtisar Angka Audit
                </span>
                <span className="text-xs font-mono tabular-nums text-muted">
                  n = {overview.total_reviews_analyzed.toLocaleString()}
                </span>
              </div>

              <dl className="divide-y divide-rule text-sm">
                <div className="py-2.5 flex items-baseline justify-between gap-4">
                  <dt className="text-ink-2">Rekomendasi Steam (Jempol Naik)</dt>
                  <dd className="font-mono tabular-nums font-medium text-steel">
                    {overview.steam_recommended_rate.toFixed(2)}%
                  </dd>
                </div>

                <div className="py-2.5 flex items-baseline justify-between gap-4">
                  <dt className="text-ink-2">Ulasan Berisi Makian / Toksik</dt>
                  <dd className="font-mono tabular-nums font-medium text-ink">
                    {overview.toxic_review_rate.toFixed(2)}%
                  </dd>
                </div>

                <div className="py-2.5 flex items-baseline justify-between gap-4">
                  <dt className="text-ink-2">Indeks Ketoksikan Komposit</dt>
                  <dd className="font-mono tabular-nums font-medium text-ink">
                    {overview.community_toxicity_index.toFixed(1)} / 100
                  </dd>
                </div>

                <div className="py-2.5 flex items-baseline justify-between gap-4">
                  <dt className="text-ink-2">Skor Hambatan Pemain Baru</dt>
                  <dd className="font-mono tabular-nums font-semibold text-accent-text">
                    {overview.beginner_barrier_index.toFixed(1)} / 100
                  </dd>
                </div>

                <div className="pt-2.5 pb-0.5 flex items-baseline justify-between gap-4">
                  <dt className="text-ink-2">Suka Game, Keluhkan Komunitas</dt>
                  <dd className="font-mono tabular-nums font-medium text-ochre">
                    {overview.toxic_positive_divergence_rate.toFixed(2)}%
                  </dd>
                </div>
              </dl>
            </div>
          </div>
        </div>
      </header>
    </>
  );
}
