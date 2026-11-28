import React from "react";
import { PlaytimeDistribution } from "@/types/dashboard";

interface PlaytimeBreakdownCardProps {
  tiers: PlaytimeDistribution[];
}

const TIER_LABELS: Record<string, string> = {
  "Novice (<50h)": "Pemula (<50 jam)",
  "Intermediate (50-500h)": "Menengah (50 hingga 500 jam)",
  "Advanced (500-2000h)": "Mahir (500 hingga 2,000 jam)",
  "Veteran (2000h+)": "Veteran (>2,000 jam)",
};

export function PlaytimeBreakdownCard({ tiers }: PlaytimeBreakdownCardProps) {
  const maxPct = Math.max(20, ...tiers.map((t) => t.toxic_percentage));

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2 pb-3 border-b-2 border-rule-2">
        <h3 className="font-editorial text-xl sm:text-2xl font-normal tracking-tight text-ink">
          Keluhan Toksisitas per Jam Bermain
        </h3>
        <span className="text-xs font-sans text-muted">
          Rasio ulasan bermuatan kata kasar
        </span>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left text-sm font-sans border-collapse">
          <thead>
            <tr className="border-b border-rule text-xs text-muted">
              <th className="py-2.5 pr-4 font-medium">Kelompok Jam</th>
              <th className="py-2.5 px-3 font-medium text-right">Ulasan</th>
              <th className="py-2.5 px-3 font-medium text-right">Toksik</th>
              <th className="py-2.5 px-3 font-medium text-right">Rasio</th>
              <th className="py-2.5 pl-4 font-medium w-28 sm:w-36">Proporsi</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-rule">
            {tiers.map((item) => {
              const barWidth = Math.max(3, (item.toxic_percentage / maxPct) * 100);
              return (
                <tr key={item.tier} className="hover:bg-paper-2 transition-colors">
                  <td className="py-3 pr-4 text-ink font-medium whitespace-nowrap">
                    {TIER_LABELS[item.tier] ?? item.tier}
                  </td>
                  <td className="py-3 px-3 text-right font-mono tabular-nums text-ink-2 text-xs">
                    {item.total_reviews.toLocaleString()}
                  </td>
                  <td className="py-3 px-3 text-right font-mono tabular-nums text-ink text-xs">
                    {item.toxic_count.toLocaleString()}
                  </td>
                  <td className="py-3 px-3 text-right font-mono tabular-nums text-accent-text font-medium text-xs">
                    {item.toxic_percentage.toFixed(2)}%
                  </td>
                  <td className="py-3 pl-4">
                    <div className="w-full h-1.5 bg-paper-2 overflow-hidden">
                      <div
                        className="h-full bg-accent"
                        style={{ width: `${barWidth}%` }}
                      />
                    </div>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <p className="text-xs sm:text-sm text-ink-2 leading-relaxed pt-1">
        Pemain veteran dengan jam terbang di atas{" "}
        <span className="font-mono tabular-nums text-ink">2,000</span> jam justru
        mencatat keluhan toksisitas tertinggi. Semakin lama pemain berada di
        antrean kompetitif, ekspektasi terhadap kesempurnaan tim semakin tinggi.
      </p>
    </div>
  );
}
