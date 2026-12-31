"use client";

import { useEffect, useRef, useState } from "react";
import { ChevronDown, ChevronUp } from "lucide-react";
import type { NovaSignalsResponse } from "@/lib/novaApi";
import { useAuth } from "@/components/auth/AuthProvider";
import { playSignalChime } from "@/lib/memberPrefs";

function fmt(v: number | null | undefined, dec: number): string {
  return v == null || !Number.isFinite(v) ? "—" : Number(v).toFixed(dec);
}

/**
 * One clear answer for the open chart: AL / SAT / BEKLE, entry, stop, TP1 / TP2, R:R, the AI confidence score and
 * the honest out-of-sample hit rate and profit factor of this pair and timeframe (never the in-sample replay).
 */
export function NovaSignalClarityCard({ pack, decimals }: { pack: NovaSignalsResponse | null; decimals: number }) {
  const { user } = useAuth();
  const [open, setOpen] = useState(true);
  const lastChimed = useRef<string | null>(null);
  const sig = pack?.last_signal || null;
  const live = !!sig && sig.outcome === "OPEN";
  const dir = live ? (sig!.direction === "BUY" ? "AL" : "SAT") : "BEKLE";

  useEffect(() => {
    if (!user || !sig || !live) return;
    if (lastChimed.current === null) {
      lastChimed.current = sig.id; // no chime for the signal already open when the chart loads
      return;
    }
    if (lastChimed.current !== sig.id) {
      lastChimed.current = sig.id;
      playSignalChime(sig.direction === "BUY" ? "BUY" : "SELL");
    }
  }, [user, sig, live]);

  if (!pack || !pack.enabled) return null;
  const acc = pack.accuracy_pct;
  const pf = pack.profit_factor;
  const n = pack.resolved_count ?? 0;
  const minSample = pack.min_display_sample ?? (String(pack.effective_timeframe || "").toLowerCase() === "4h" ? 6 : 8);
  const isShielded = Boolean(pack.shield_active || pack.precision_shield?.active);
  const isBelowMin = acc == null || !Number.isFinite(Number(acc)) || n < minSample;
  const oosBadgeText = isBelowMin
    ? isShielded
      ? "🛡️ Eğitiliyor"
      : `⏳ Kalibre (${n}/${minSample})`
    : `%${Number(acc).toFixed(1)}`;
  const rr = live ? Math.max(sig!.tp2_r || 0, sig!.tp1_r || 0) : null;
  const tone = dir === "AL" ? "text-long border-long/50 bg-long/10" : dir === "SAT" ? "text-short border-short/50 bg-short/10" : "text-gold border-gold/40 bg-gold/10";

  return (
    <div
      data-testid="nova-signal-card"
      className="absolute top-2 right-2 z-[205] w-[210px] rounded-xl border border-hairline bg-panel/90 backdrop-blur shadow-lg text-[11px] text-ink"
    >
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="w-full flex items-center justify-between gap-2 px-2.5 py-1.5"
        aria-expanded={open}
      >
        <span className={`px-2 py-0.5 rounded-md border font-bold text-xs ${tone}`} data-testid="nova-signal-card-dir">
          {dir}
        </span>
        <span className="text-muted truncate">{pack.timeframe_label_tr} · AI Sinyal</span>
        {open ? <ChevronUp className="w-3.5 h-3.5 text-muted" /> : <ChevronDown className="w-3.5 h-3.5 text-muted" />}
      </button>
      {open && (
        <div className="px-2.5 pb-2 space-y-1 font-mono">
          {live ? (
            <>
              <Row k="Giriş" v={fmt(sig!.entry_price, decimals)} />
              <Row k="Stop" v={fmt(sig!.sl_price, decimals)} cls="text-short" />
              <Row k="TP1" v={fmt(sig!.tp1_price, decimals)} cls="text-long" />
              <Row k="TP2" v={fmt(sig!.tp2_price, decimals)} cls="text-long" />
              <Row k="R:R" v={rr ? `1 : ${rr.toFixed(2)}` : "—"} />
              <Row k="AI Güven Skoru" v={`%${Math.round(sig!.score)}`} cls="text-gold" />
            </>
          ) : (
            <div className="font-sans text-muted leading-snug">Şu an açık AI sinyali yok; yapısal tetik ve teyit bekleniyor.</div>
          )}
          <div className="pt-1 mt-1 border-t border-hairline space-y-1" data-testid="nova-signal-card-oos">
            <Row
              k="OOS İsabet"
              v={oosBadgeText}
              cls={!isBelowMin && acc != null && acc >= 60 ? "text-long" : isShielded ? "text-sky-200" : "text-muted"}
            />
            <Row k="PF" v={isBelowMin || pf == null ? "—" : pf.toFixed(2)} />
            <div className="font-sans text-[10px] text-muted">{n} sonuçlanmış örneklem dışı sinyal</div>
          </div>
        </div>
      )}
    </div>
  );
}

function Row({ k, v, cls = "" }: { k: string; v: string; cls?: string }) {
  return (
    <div className="flex items-center justify-between gap-2">
      <span className="font-sans text-muted">{k}</span>
      <span className={`tabular-nums ${cls}`}>{v}</span>
    </div>
  );
}
