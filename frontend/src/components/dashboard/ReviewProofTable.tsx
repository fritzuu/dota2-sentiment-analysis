"use client";

import React, { useEffect, useState } from "react";
import { Badge } from "@/components/ui/Badge";
import {
  ChevronLeft,
  ChevronRight,
  Download,
  ExternalLink,
  FileSpreadsheet,
  SearchIcon,
  SteamThumbsDown,
  SteamThumbsUp,
} from "@/components/ui/Icons";
import { fetchReviews } from "@/lib/api";
import { ReviewItemDetail } from "@/types/dashboard";

export function ReviewProofTable() {
  const [reviews, setReviews] = useState<ReviewItemDetail[]>([]);
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(10);
  const [totalPages, setTotalPages] = useState(1);
  const [totalRecords, setTotalRecords] = useState(0);
  const [toxicityFilter, setToxicityFilter] = useState<"all" | "toxic" | "civil">("all");
  const [beginnerFilter, setBeginnerFilter] = useState<"all" | "hostile" | "welcoming">("all");
  const [searchInput, setSearchInput] = useState("");
  const [activeSearch, setActiveSearch] = useState("");
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    let isMounted = true;
    const run = async () => {
      setLoading(true);
      try {
        const res = await fetchReviews({
          page,
          pageSize,
          toxicityFilter: toxicityFilter !== "all" ? toxicityFilter : undefined,
          beginnerFilter: beginnerFilter !== "all" ? beginnerFilter : undefined,
          search: activeSearch ? activeSearch : undefined,
        });
        if (isMounted) {
          setReviews(res.reviews);
          setTotalPages(res.total_pages);
          setTotalRecords(res.total_records);
        }
      } catch (err) {
        console.error("Failed to load reviews:", err);
      } finally {
        if (isMounted) setLoading(false);
      }
    };
    void run();
    return () => {
      isMounted = false;
    };
  }, [page, pageSize, toxicityFilter, beginnerFilter, activeSearch]);

  const handleSearchSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    setPage(1);
    setActiveSearch(searchInput.trim());
  };

  const handleFilterChange = (tox: "all" | "toxic" | "civil", beg: "all" | "hostile" | "welcoming" = "all") => {
    setPage(1);
    setToxicityFilter(tox);
    setBeginnerFilter(beg);
  };

  return (
    <div className="space-y-6">
      {/* Archival Ledger Header Bar */}
      <div className="flex flex-col lg:flex-row lg:items-end justify-between pb-6 border-b-2 border-rule-2 gap-5">
        <div className="space-y-1">
          <h2 className="font-editorial text-2xl sm:text-3xl font-normal text-ink tracking-tight">
            Arsip Ulasan Pemain Steam
          </h2>
          <p className="text-sm text-muted">
            Menampilkan{" "}
            <strong className="text-ink font-mono tabular-nums">
              {totalRecords.toLocaleString()}
            </strong>{" "}
            sampel ulasan asli beserta label klasifikasi teks dan kata pemicu.
          </p>
        </div>

        {/* Downloads & Search Control Bar */}
        <div className="flex flex-wrap items-center gap-2">
          <a
            href="/api/v1/dota2/download/csv"
            download="dota2_community_reviews_2674.csv"
            aria-label="Unduh dataset ulasan format CSV"
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-[3px] text-xs font-sans font-medium bg-paper-2 hover:bg-paper-3 text-ink border border-rule-2 transition-colors active:translate-y-[1px]"
          >
            <Download className="w-3.5 h-3.5 text-sage" aria-hidden="true" />
            <span>Unduh CSV</span>
          </a>

          <a
            href="/api/v1/dota2/download/parquet"
            download="dota2_community_reviews_2674.parquet"
            aria-label="Unduh dataset ulasan format Parquet"
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-[3px] text-xs font-sans font-medium bg-paper-2 hover:bg-paper-3 text-ink-2 border border-rule transition-colors active:translate-y-[1px]"
          >
            <FileSpreadsheet className="w-3.5 h-3.5 text-steel" aria-hidden="true" />
            <span>Parquet</span>
          </a>

          <form onSubmit={handleSearchSubmit} className="flex items-center gap-1.5 w-full sm:w-auto mt-1 sm:mt-0">
            <div className="relative flex-1 sm:flex-initial">
              <SearchIcon
                className="w-3.5 h-3.5 text-muted absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none"
                aria-hidden="true"
              />
              <input
                type="text"
                value={searchInput}
                onChange={(e) => setSearchInput(e.target.value)}
                placeholder="Cari kata (smurf, noob)…"
                autoComplete="off"
                spellCheck={false}
                aria-label="Cari kata kunci dalam ulasan"
                className="w-full sm:w-52 rounded-[3px] bg-paper-2 border border-rule-2 pl-8 pr-3 py-1.5 text-xs text-ink placeholder:text-muted focus:border-accent transition-colors font-sans"
              />
            </div>
            <button
              type="submit"
              className="px-3 py-1.5 rounded-[3px] bg-paper-3 hover:bg-rule text-xs font-sans font-medium text-ink border border-rule-2 transition-colors cursor-pointer active:translate-y-[1px]"
            >
              Cari
            </button>
            {activeSearch && (
              <button
                type="button"
                onClick={() => {
                  setSearchInput("");
                  setActiveSearch("");
                  setPage(1);
                }}
                className="text-xs text-muted hover:text-ink px-1.5 cursor-pointer font-sans"
              >
                Reset
              </button>
            )}
          </form>
        </div>
      </div>

      {/* Filter Strip & Page Size Selector */}
      <div className="flex flex-wrap items-center justify-between gap-3 text-xs font-sans">
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={() => handleFilterChange("all", "all")}
            className={`px-3 py-1.5 rounded-[3px] text-xs whitespace-nowrap transition-colors cursor-pointer border active:translate-y-[1px] ${
              toxicityFilter === "all" && beginnerFilter === "all"
                ? "bg-ink text-paper border-ink font-semibold"
                : "bg-paper-2 text-ink-2 border-rule hover:border-rule-2"
            }`}
          >
            Semua ({totalRecords.toLocaleString()})
          </button>
          <button
            type="button"
            onClick={() => handleFilterChange("toxic", "all")}
            className={`px-3 py-1.5 rounded-[3px] text-xs whitespace-nowrap transition-colors cursor-pointer border active:translate-y-[1px] ${
              toxicityFilter === "toxic"
                ? "bg-accent text-accent-ink border-accent font-semibold"
                : "bg-paper-2 text-ink-2 border-rule hover:border-rule-2"
            }`}
          >
            Toksik / Kasar
          </button>
          <button
            type="button"
            onClick={() => handleFilterChange("civil", "all")}
            className={`px-3 py-1.5 rounded-[3px] text-xs whitespace-nowrap transition-colors cursor-pointer border active:translate-y-[1px] ${
              toxicityFilter === "civil" && beginnerFilter === "all"
                ? "bg-sage text-paper border-sage font-semibold"
                : "bg-paper-2 text-ink-2 border-rule hover:border-rule-2"
            }`}
          >
            Sopan / Ramah
          </button>
          <button
            type="button"
            onClick={() => handleFilterChange("all", "hostile")}
            className={`px-3 py-1.5 rounded-[3px] text-xs whitespace-nowrap transition-colors cursor-pointer border active:translate-y-[1px] ${
              beginnerFilter === "hostile"
                ? "bg-ochre text-paper border-ochre font-semibold"
                : "bg-paper-2 text-ink-2 border-rule hover:border-rule-2"
            }`}
          >
            Menolak Pemula
          </button>
        </div>

        <div className="flex items-center gap-2 text-muted font-sans">
          <span>Tampilkan:</span>
          <select
            value={pageSize}
            onChange={(e) => {
              setPageSize(Number(e.target.value));
              setPage(1);
            }}
            aria-label="Pilih jumlah baris ulasan per halaman"
            className="bg-paper-2 border border-rule-2 rounded-[3px] px-2.5 py-1 text-xs text-ink font-sans"
          >
            <option value={10}>10 ulasan</option>
            <option value={25}>25 ulasan</option>
            <option value={50}>50 ulasan</option>
          </select>
        </div>
      </div>

      {/* Ruled Archival Review Stream */}
      <div className="divide-y divide-rule border-t border-b border-rule">
        {loading ? (
          <div className="py-16 text-center text-muted font-sans text-sm">
            Memuat arsip ulasan Steam…
          </div>
        ) : reviews.length === 0 ? (
          <div className="py-16 text-center text-muted font-sans text-sm">
            Tidak ditemukan ulasan yang cocok dengan kriteria pencarian.
          </div>
        ) : (
          reviews.map((r, i) => (
            <article
              key={r.recommendation_id || i}
              className="py-5 sm:py-6 flex flex-col md:flex-row gap-4 sm:gap-6 hover:bg-paper-2/50 transition-colors"
            >
              {/* Left Column: Player Record Metadata */}
              <div className="w-full md:w-52 shrink-0 flex flex-row md:flex-col flex-wrap items-center md:items-start justify-between md:justify-start gap-2 text-xs">
                <div className="inline-flex items-center gap-1.5 font-medium font-sans">
                  {r.voted_up ? (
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
                </div>

                <div className="text-ink-2 text-xs font-sans">
                  <span className="font-mono tabular-nums">{r.playtime_hours.toLocaleString()}</span> jam main
                </div>

                <div className="text-muted text-[11px] font-sans">
                  {r.author_name ? `${r.author_name}, ` : ""}
                  <span className="font-mono tabular-nums">#{r.recommendation_id?.slice(-6) || i + 1}</span>
                </div>

                {r.review_url && (
                  <a
                    href={r.review_url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1 text-xs text-steel hover:underline underline-offset-4 font-sans pt-0.5"
                  >
                    <span>Bukti di Steam</span>
                    <ExternalLink className="w-3 h-3" aria-hidden="true" />
                  </a>
                )}
              </div>

              {/* Right Column: Verbatim Quote & Classification Annotations */}
              <div className="flex-1 space-y-3">
                <p className="font-editorial text-sm sm:text-base text-ink leading-relaxed">
                  &ldquo;{r.review_text}&rdquo;
                </p>

                <div className="flex flex-wrap items-center gap-2 text-xs font-sans">
                  <Badge variant={r.is_toxic ? "danger" : "success"}>
                    {r.is_toxic ? "Toksik / Kasar" : "Sopan / Bersahabat"}
                  </Badge>

                  <Badge
                    variant={
                      r.beginner_friendliness === "Hostile to Beginners"
                        ? "warning"
                        : r.beginner_friendliness === "Welcoming"
                        ? "steam"
                        : "neutral"
                    }
                  >
                    {r.beginner_friendliness === "Hostile to Beginners"
                      ? "Menolak Pemula"
                      : r.beginner_friendliness === "Welcoming"
                      ? "Ramah Pemula"
                      : "Netral"}
                  </Badge>

                  {r.detected_keywords && r.detected_keywords.length > 0 && (
                    <div className="flex flex-wrap items-center gap-1.5 pl-1">
                      <span className="text-muted">Pemicu:</span>
                      {r.detected_keywords.map((kw, idx) => (
                        <code
                          key={idx}
                          className="px-1.5 py-0.5 rounded-[2px] text-[11px] font-mono bg-paper-2 border border-rule text-ink-2"
                        >
                          {kw}
                        </code>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            </article>
          ))
        )}
      </div>

      {/* Pagination Bar */}
      <div className="pt-2 flex flex-col sm:flex-row items-center justify-between gap-4 text-xs font-sans text-muted">
        <div>
          Menampilkan{" "}
          <strong className="text-ink font-mono tabular-nums">
            {totalRecords === 0 ? 0 : (page - 1) * pageSize + 1}
          </strong>{" "}
          hingga{" "}
          <strong className="text-ink font-mono tabular-nums">
            {Math.min(totalRecords, page * pageSize)}
          </strong>{" "}
          dari{" "}
          <strong className="text-ink font-mono tabular-nums">
            {totalRecords.toLocaleString()}
          </strong>{" "}
          ulasan
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setPage((p) => Math.max(1, p - 1))}
            disabled={page <= 1 || loading}
            aria-label="Halaman Sebelumnya"
            className="inline-flex items-center gap-1 px-3 py-1.5 rounded-[3px] bg-paper-2 hover:bg-paper-3 border border-rule text-ink-2 disabled:opacity-40 disabled:cursor-not-allowed transition-colors cursor-pointer active:translate-y-[1px]"
          >
            <ChevronLeft className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Sebelumnya</span>
          </button>

          <span className="px-3 py-1.5 rounded-[3px] bg-paper-2 border border-rule-2 text-ink font-mono tabular-nums">
            {page} / {totalPages}
          </span>

          <button
            type="button"
            onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
            disabled={page >= totalPages || loading}
            aria-label="Halaman Berikutnya"
            className="inline-flex items-center gap-1 px-3 py-1.5 rounded-[3px] bg-paper-2 hover:bg-paper-3 border border-rule text-ink-2 disabled:opacity-40 disabled:cursor-not-allowed transition-colors cursor-pointer active:translate-y-[1px]"
          >
            <span>Berikutnya</span>
            <ChevronRight className="w-3.5 h-3.5" aria-hidden="true" />
          </button>
        </div>
      </div>
    </div>
  );
}
