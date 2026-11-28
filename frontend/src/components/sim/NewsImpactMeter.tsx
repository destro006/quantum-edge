"use client";

import { Newspaper, Radio } from "lucide-react";
import type { NewsMeter, SimPosition } from "@/lib/types";
import { fmtUsd, newsLabelText, newsToneClass } from "@/lib/format";
import { useTerminalStore } from "@/store/useTerminalStore";

export function NewsImpactMeter({ meter, positions }: { meter: NewsMeter; positions: SimPosition[] }) {
  const locale = useTerminalStore((s) => s.locale);
  const isTr = locale === "tr";
  const pct = Math.max(-100, Math.min(100, Math.round(meter.aggregate_weight * 100)));
  const fillLeft = pct >= 0 ? 50 : 50 + pct / 2;
  const fillWidth = Math.abs(pct) / 2;
  const catalysts = meter.catalysts ?? [];

  const stats: { label: string; value: string }[] = [
    { label: isTr ? "Haber kaynaklı çıkışlar" : "News-driven exits", value: `${meter.news_driven_exits} / ${meter.total_exits}` },
    { label: isTr ? "Haberle sıkılaştırılan stop" : "Stops tightened by news", value: String(meter.news_tightened_stops) },
    { label: isTr ? "Desteklenen girişler" : "Entries boosted", value: String(meter.news_boosted_entries) },
    { label: isTr ? "Engellenen girişler" : "Entries blocked", value: String(meter.news_blocked_entries) },
    { label: isTr ? "Haberle korunan kâr" : "News-protected profit", value: fmtUsd(meter.news_protected_pnl) },
    { label: isTr ? "Haber etki oranı" : "Decisions shaped by news", value: `%${meter.influence_share_pct.toFixed(1)}` },
  ];

  return (
    <section className="p-4 rounded bg-panel border border-hairline space-y-3 h-full flex flex-col justify-between">
      <div className="space-y-3">
        <div className="flex items-start justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-ink flex items-center gap-1.5">
              <Newspaper className="w-4 h-4 text-gold" />
              {isTr ? "Haber Etki Ağırlığı (𝕏 & Makro)" : "News impact weight"}
            </h2>
            <p className="text-[11px] text-muted">{meter.source}</p>
          </div>
          <span className={`px-2 py-0.5 rounded border text-[11px] font-medium shrink-0 ${newsToneClass(meter.label)}`}>
            {newsLabelText(meter.label, locale)}
          </span>
        </div>

        <div>
          <div className="flex items-baseline justify-between">
            <span className="font-mono text-2xl font-bold tabular-nums text-ink">
              {pct > 0 ? "+" : ""}
              {pct}
            </span>
            <span className="text-[11px] text-muted">
              {isTr ? "−100 çelişkili · 0 nötr · +100 onaylı" : "−100 contradicts · +100 confirms"}
            </span>
          </div>
          <div
            className="relative mt-1.5 h-2.5 rounded bg-canvas border border-hairline overflow-hidden"
            role="meter"
            aria-valuemin={-100}
            aria-valuemax={100}
            aria-valuenow={pct}
            aria-label={isTr ? "Toplam haber etki ağırlığı" : "Aggregate news impact weight"}
          >
            <span className="absolute top-0 bottom-0 left-1/2 w-px bg-muted/50" />
            <span
              className={`absolute top-0 bottom-0 transition-all duration-500 motion-reduce:transition-none ${
                pct >= 0 ? "bg-long" : "bg-short"
              }`}
              style={{ left: `${fillLeft}%`, width: `${fillWidth}%` }}
            />
          </div>
        </div>

        <dl className="grid grid-cols-2 gap-x-3 gap-y-2">
          {stats.map((s) => (
            <div key={s.label}>
              <dt className="text-[11px] text-muted">{s.label}</dt>
              <dd className="font-mono text-xs font-semibold tabular-nums text-ink">{s.value}</dd>
            </div>
          ))}
        </dl>

        {catalysts.length > 0 && (
          <div className="pt-2 border-t border-hairline space-y-1.5">
            <div className="text-[11px] text-gold font-medium flex items-center gap-1.5">
              <Radio className="w-3 h-3" />
              <span>{isTr ? "Canlı 𝕏 & Makro Katalizörler" : "Live Catalysts"}</span>
            </div>
            <ul className="space-y-1.5">
              {catalysts.slice(0, 3).map((c) => {
                const sc = c.sentiment_score ?? 0;
                return (
                  <li key={c.id} className="p-2 rounded bg-canvas border border-hairline/70 text-[11px] space-y-0.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[10px] font-mono text-gold truncate">
                        {c.source_type} · {(c.assets ?? []).slice(0, 2).join(", ") || c.provider}
                      </span>
                      <span
                        className={`font-mono text-[10px] font-semibold ${
                          sc > 0.08 ? "text-long" : sc < -0.08 ? "text-short" : "text-muted"
                        }`}
                      >
                        {sc >= 0 ? "+" : ""}
                        {sc.toFixed(2)}
                      </span>
                    </div>
                    <p className="text-ink/90 leading-snug line-clamp-2">{c.title_tr}</p>
                  </li>
                );
              })}
            </ul>
          </div>
        )}
      </div>

      {positions.length > 0 && (
        <div className="pt-2 border-t border-hairline space-y-1.5">
          <div className="text-[11px] text-muted">
            {isTr ? "Açık pozisyon bazlı: giriş → güncel ağırlık" : "Per position: weight at entry → now"}
          </div>
          <ul className="space-y-1 max-h-36 overflow-y-auto">
            {positions.slice(0, 10).map((p) => {
              const shift = p.news_weight_current - p.news_weight_entry;
              return (
                <li key={p.id} className="flex items-center justify-between gap-2 text-[11px]">
                  <span className="font-mono text-ink truncate">
                    {p.symbol}{" "}
                    <span className={p.direction === "BUY" ? "text-long" : "text-short"}>
                      {p.direction === "BUY" ? (isTr ? "AL" : "L") : isTr ? "SAT" : "S"}
                    </span>
                  </span>
                  <span className="font-mono tabular-nums text-muted">
                    {p.news_weight_entry >= 0 ? "+" : ""}
                    {p.news_weight_entry.toFixed(2)} →{" "}
                    <span className={shift < -0.2 ? "text-short" : shift > 0.2 ? "text-long" : "text-ink"}>
                      {p.news_weight_current >= 0 ? "+" : ""}
                      {p.news_weight_current.toFixed(2)}
                    </span>
                  </span>
                  <span className={`px-1.5 rounded border text-[10px] ${newsToneClass(p.news_label_current)}`}>
                    {newsLabelText(p.news_label_current, locale)}
                  </span>
                </li>
              );
            })}
          </ul>
        </div>
      )}
    </section>
  );
}
