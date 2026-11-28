import React from "react";
import { KeywordFrequency } from "@/types/dashboard";

interface KeywordsCloudCardProps {
  keywords: KeywordFrequency[];
}

export function KeywordsCloudCard({ keywords }: KeywordsCloudCardProps) {
  const maxFreq = Math.max(1, ...keywords.map((k) => k.frequency));

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-baseline justify-between gap-2 pb-3 border-b-2 border-rule-2">
        <h3 className="font-editorial text-xl sm:text-2xl font-normal tracking-tight text-ink">
          Kata Kunci Paling Sering Muncul
        </h3>
        <div className="flex items-center gap-4 text-xs text-muted">
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2 h-2 bg-accent inline-block" aria-hidden="true" />
            <span>Kasar</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2 h-2 bg-sage inline-block" aria-hidden="true" />
            <span>Suportif</span>
          </span>
        </div>
      </div>

      <ul className="divide-y divide-rule text-sm font-sans">
        {keywords.map((kw) => {
          const isToxic = kw.category === "toxic";
          const widthPct = Math.max(4, (kw.frequency / maxFreq) * 100);
          return (
            <li
              key={kw.keyword}
              className="py-2 flex items-center justify-between gap-3"
            >
              <div className="flex items-center gap-2.5 min-w-0">
                <span
                  className={`w-1.5 h-3.5 shrink-0 ${
                    isToxic ? "bg-accent" : "bg-sage"
                  }`}
                  aria-hidden="true"
                />
                <span className="font-mono text-xs sm:text-sm text-ink truncate">
                  {kw.keyword}
                </span>
              </div>

              <div className="flex items-center gap-3 shrink-0 w-36 sm:w-44 justify-end">
                <div className="w-20 sm:w-28 h-1 bg-paper-2 overflow-hidden">
                  <div
                    className={`h-full ${isToxic ? "bg-accent" : "bg-sage"}`}
                    style={{ width: `${widthPct}%` }}
                  />
                </div>
                <span className="text-xs text-muted w-12 text-right font-sans">
                  <span className="font-mono tabular-nums text-ink-2">{kw.frequency}</span> kali
                </span>
              </div>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
