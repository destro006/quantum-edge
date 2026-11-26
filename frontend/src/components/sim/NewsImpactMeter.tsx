"use client";

import { Newspaper } from "lucide-react";
import type { NewsMeter, SimPosition } from "@/lib/types";
import { fmtUsd, newsLabelText, newsToneClass } from "@/lib/format";
import { useTerminalStore } from "@/store/useTerminalStore";

export function NewsImpactMeter({ meter, positions }: { meter: NewsMeter; positions: SimPosition[] }) {
  const locale = useTerminalStore((s) => s.locale);
  const isTr = locale === "tr";
  const pct = Math.max(-100, Math.min(100, Math.round(meter.aggregate_weight * 100)));
  const fillLeft = pct >= 0 ? 50 : 50 + pct / 2;
  const fillWidth = Math.abs(pct) / 2;

  const stats: { label: string; value: string }[] = [
    { label: isTr ? "Haber kaynaklı çıkışlar" : "News-driven exits", value: `${meter.news_driven_exits} / ${meter.total_exits}` },
    { label: isTr ? "Haberle sıkılaştırılan stop" : "Stops tightened by news", value: String(meter.news_tightened_stops) },
    { label: isTr ? "Desteklenen girişler" : "Entries boosted", value: String(meter.news_boosted_entries) },
    { label: isTr ? "Engellenen girişler" : "Entries blocked", value: String(meter.news_blocked_entries) },
    { label: isTr ? "Haberle korunan kâr" : "News-protected profit", value: fmtUsd(meter.news_protected_pnl) },
    { label: isTr ? "Haber etki oranı" : "Decisions shaped by news", value: `%${meter.influence_share_pct.toFixed(1)}` },
  ];

  return (
    <section className="p-4 rounded bg-panel border border-hairline space-y-3 h-full">
      <div className="flex items-start justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold text-ink flex items-center gap-1.5">
            <Newspaper className="w-4 h-4 text-gold" />
            {isTr ? "Haber Etki Ağırlığı" : "News impact weight"}
          </h2>
          <p className="text-[11px] text-muted">{meter.source}</p>
        </div>
        <span className={`px-2 py-0.5 rounded border text-[11px] font-medium ${newsToneClass(meter.label)}`}>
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
            {isTr ? "−100 çelişkili · +100 onaylı" : "−100 contradicts · +100 confirms"}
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

      {positions.length > 0 && (
        <div className="pt-2 border-t border-hairline space-y-1.5">
          <div className="text-[11px] text-muted">
            {isTr ? "Pozisyon bazlı: giriş → güncel ağırlık" : "Per position: weight at entry → now"}
          </div>
          <ul className="space-y-1 max-h-40 overflow-y-auto">
            {positions.slice(0, 12).map((p) => {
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
