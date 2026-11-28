"use client";

import { useEffect, useState } from "react";
import { Sparkles, Target, X } from "lucide-react";
import type {
  PersonalBuySellSettings,
  PersonalConfig,
  PersonalSignalsResponse,
} from "@/lib/personalApi";

const DEFAULT_BS: PersonalBuySellSettings = {
  preset: "BALANCED",
  supertrend_period: 10,
  supertrend_mult: 3.0,
  ema_filter_period: 21,
  noise_guard_enabled: true,
  adx_min_threshold: 18.0,
  min_signal_gap_bars: 8,
  sl_atr_mult: 1.35,
  tp1_rr_mult: 1.65,
  tp2_rr_mult: 2.75,
};

export function PersonalBuySellModal({
  open,
  config,
  signalData,
  onClose,
  onUpdateConfig,
}: {
  open: boolean;
  config: PersonalConfig;
  signalData: PersonalSignalsResponse | null;
  onClose: () => void;
  onUpdateConfig: (patch: Partial<PersonalConfig>) => void;
}) {
  const showSignals = config.show_buy_sell_signals ?? config.show_past_markers ?? true;
  const aiMode = Boolean(config.buy_sell_ai_mode);
  const [draft, setDraft] = useState<PersonalBuySellSettings>(config.buy_sell_settings ?? DEFAULT_BS);

  useEffect(() => {
    if (config.buy_sell_settings) {
      setDraft(config.buy_sell_settings);
    }
  }, [config.buy_sell_settings, open]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target?.isContentEditable
      ) {
        return;
      }
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  const selectPreset = (preset: "SCALP" | "BALANCED" | "TREND") => {
    const presetMap: Record<"SCALP" | "BALANCED" | "TREND", PersonalBuySellSettings> = {
      SCALP: {
        preset: "SCALP",
        supertrend_period: 7,
        supertrend_mult: 2.2,
        ema_filter_period: 13,
        noise_guard_enabled: true,
        adx_min_threshold: 16,
        min_signal_gap_bars: 5,
        sl_atr_mult: 1.15,
        tp1_rr_mult: 1.5,
        tp2_rr_mult: 2.4,
      },
      BALANCED: {
        preset: "BALANCED",
        supertrend_period: 10,
        supertrend_mult: 3.0,
        ema_filter_period: 21,
        noise_guard_enabled: true,
        adx_min_threshold: 18,
        min_signal_gap_bars: 8,
        sl_atr_mult: 1.35,
        tp1_rr_mult: 1.65,
        tp2_rr_mult: 2.75,
      },
      TREND: {
        preset: "TREND",
        supertrend_period: 14,
        supertrend_mult: 3.6,
        ema_filter_period: 34,
        noise_guard_enabled: true,
        adx_min_threshold: 22,
        min_signal_gap_bars: 12,
        sl_atr_mult: 1.65,
        tp1_rr_mult: 1.85,
        tp2_rr_mult: 3.25,
      },
    };
    const next = presetMap[preset];
    setDraft(next);
    onUpdateConfig({
      show_buy_sell_signals: true,
      buy_sell_ai_mode: false,
      buy_sell_settings: { ...next, apply_preset_defaults: true },
    });
  };

  const saveManualSettings = () => {
    onUpdateConfig({
      show_buy_sell_signals: showSignals,
      buy_sell_settings: { ...draft, preset: "CUSTOM" },
    });
    onClose();
  };

  const aiCal = signalData?.ai_calibrated;

  return (
    <div
      onClick={onClose}
      className="fixed inset-0 z-[60] bg-black/70 backdrop-blur-[2px] flex items-end sm:items-center justify-center p-0 sm:p-4 pt-[var(--qe-safe-top)] pb-[var(--qe-safe-bottom)]"
    >
      <div
        data-testid="personal-buy-sell-modal"
        onClick={(e) => e.stopPropagation()}
        className="w-full sm:max-w-[480px] max-h-[88dvh] rounded-t-2xl sm:rounded-2xl bg-[#0F141C] border border-[#26344B] shadow-2xl flex flex-col overflow-hidden"
      >
        <div className="sm:hidden w-10 h-1 rounded-full bg-[#2B384E] mx-auto mt-2 shrink-0" />

        <div className="h-12 px-4 border-b border-[#1E2636] bg-[#0B0F17] flex items-center justify-between shrink-0">
          <div className="flex items-center gap-2">
            <Target className="w-4 h-4 text-gold" />
            <h2 className="text-sm font-bold text-ink">BUY / SELL Sinyal &amp; AI Motoru</h2>
          </div>
          <button
            type="button"
            data-testid="buy-sell-modal-close-btn"
            onClick={onClose}
            className="p-1.5 rounded-lg hover:bg-[#151C26] text-muted hover:text-ink"
            aria-label="Kapat"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-3.5 text-xs">
          {/* 1. Master Visibility Switch */}
          <div className="p-3 rounded-xl bg-[#080B0F] border border-[#1E2636] flex items-center justify-between gap-3">
            <div>
              <div className="font-semibold text-ink">Grafikte BUY / SELL Sinyallerini Göster</div>
              <div className="text-[11px] text-muted">
                Yalnızca gerçek trend dönüşlerinde ve teyitli geri çekilmelerde üretilir (ardışık tekrar yok).
              </div>
            </div>
            <button
              type="button"
              data-testid="buy-sell-visibility-toggle"
              onClick={() => onUpdateConfig({ show_buy_sell_signals: !showSignals })}
              className={`h-8 px-3 rounded-lg border font-mono text-[11px] font-bold shrink-0 transition-colors ${
                showSignals
                  ? "bg-long/20 border-long/60 text-long"
                  : "bg-[#141B26] border-[#253044] text-muted"
              }`}
            >
              {showSignals ? "AÇIK" : "KAPALI"}
            </button>
          </div>

          {/* 2. Primary Highlighted Mode: ✨ AI ile Devam Et */}
          <div
            className={`p-3.5 rounded-xl border transition-all space-y-2.5 ${
              aiMode
                ? "bg-gradient-to-br from-emerald-500/15 via-indigo-500/10 to-[#0B0F17] border-emerald-400/60 shadow-[0_0_22px_rgba(16,185,129,0.16)]"
                : "bg-[#0B1018] border-indigo-400/35"
            }`}
          >
            <div className="flex items-start justify-between gap-2.5">
              <div className="space-y-1">
                <div className="inline-flex items-center gap-1.5 font-bold text-sm text-emerald-300">
                  <Sparkles className="w-4 h-4 text-gold" />
                  <span>✨ AI ile Devam Et (Otonom Kalibrasyon)</span>
                </div>
                <p className="text-[11px] text-muted leading-relaxed">
                  Yapay zekâ paritenin anlık volatilite rejimini (<strong className="text-ink">Trend / Sıkışma / Yatay</strong>)
                  ölçer, gürültülü testere mumlarını 4 sütunlu teyitle eler ve grafiğe{" "}
                  <strong className="text-long">BUY %XX</strong> / <strong className="text-short">SELL %XX</strong>{" "}
                  sinyalleri ile dinamik SL/TP seviyelerini otomatik işler.
                </p>
              </div>
            </div>

            {aiMode && aiCal && (
              <div className="p-2 rounded-lg bg-[#080B0F]/90 border border-emerald-400/30 grid grid-cols-3 gap-1.5 font-mono text-[10px] tabular-nums">
                <div>
                  <span className="text-muted block">Rejim</span>
                  <span className="text-emerald-300 font-semibold">{aiCal.regime_label_tr}</span>
                </div>
                <div>
                  <span className="text-muted block">Supertrend / EMA</span>
                  <span className="text-ink">
                    {aiCal.supertrend_period}·{aiCal.supertrend_mult}x / EMA {aiCal.ema_filter_period}
                  </span>
                </div>
                <div>
                  <span className="text-muted block">ADX / Koruma</span>
                  <span className="text-gold">
                    ADX {aiCal.adx_now} · {aiCal.min_signal_gap_bars} mum
                  </span>
                </div>
              </div>
            )}

            <button
              type="button"
              data-testid="buy-sell-ai-continue-btn"
              onClick={() => {
                const enabling = !aiMode;
                onUpdateConfig({
                  show_buy_sell_signals: true,
                  buy_sell_ai_mode: enabling,
                  ai_support_enabled: enabling ? true : config.ai_support_enabled,
                });
                if (enabling) onClose();
              }}
              className={`w-full h-10 rounded-xl font-bold text-xs inline-flex items-center justify-center gap-2 transition-all ${
                aiMode
                  ? "bg-emerald-500 text-[#080B0F] shadow-[0_0_18px_rgba(16,185,129,0.35)]"
                  : "bg-indigo-500/25 hover:bg-indigo-500/35 border border-indigo-400/60 text-indigo-100"
              }`}
            >
              <Sparkles className="w-4 h-4" />
              <span>{aiMode ? "✨ AI BUY/SELL Modu Aktif (Kapatmak İçin Dokun)" : "✨ AI ile Devam Et"}</span>
            </button>
          </div>

          {/* 3. Manual Presets + Fine Indicator Controls */}
          <div className="p-3.5 rounded-xl bg-[#080B0F] border border-[#1E2636] space-y-3">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-gold">Manuel BUY / SELL İndikatör Ayarları</span>
              {aiMode && (
                <span className="text-[10px] font-mono text-emerald-300">AI Otomatik Yönetiyor</span>
              )}
            </div>

            <div className="grid grid-cols-3 gap-1.5">
              {(
                [
                  ["SCALP", "⚡ Hızlı Scalp"],
                  ["BALANCED", "⚖️ Dengeli"],
                  ["TREND", "🎯 Keskin Trend"],
                ] as const
              ).map(([key, label]) => {
                const active = !aiMode && draft.preset === key;
                return (
                  <button
                    key={key}
                    type="button"
                    data-testid={`buy-sell-preset-${key.toLowerCase()}`}
                    onClick={() => selectPreset(key)}
                    className={`h-8 rounded-lg border text-[11px] font-semibold transition-colors ${
                      active
                        ? "bg-gold/20 border-gold text-gold"
                        : "bg-[#0F141C] border-[#1E2636] text-muted hover:text-ink"
                    }`}
                  >
                    {label}
                  </button>
                );
              })}
            </div>

            <div className="grid grid-cols-2 gap-2.5 pt-1">
              <label className="space-y-1">
                <span className="text-[10px] text-muted block">Supertrend ATR Çarpanı</span>
                <input
                  type="number"
                  step={0.1}
                  min={0.8}
                  max={6.0}
                  value={draft.supertrend_mult}
                  onChange={(e) =>
                    setDraft({ ...draft, preset: "CUSTOM", supertrend_mult: Number(e.target.value) || 3.0 })
                  }
                  className="w-full h-8 px-2.5 rounded-lg bg-[#0F141C] border border-[#1E2636] font-mono text-ink"
                />
              </label>

              <label className="space-y-1">
                <span className="text-[10px] text-muted block">EMA Filtre Periyodu</span>
                <input
                  type="number"
                  step={1}
                  min={5}
                  max={200}
                  value={draft.ema_filter_period}
                  onChange={(e) =>
                    setDraft({ ...draft, preset: "CUSTOM", ema_filter_period: Number(e.target.value) || 21 })
                  }
                  className="w-full h-8 px-2.5 rounded-lg bg-[#0F141C] border border-[#1E2636] font-mono text-ink"
                />
              </label>

              <label className="space-y-1">
                <span className="text-[10px] text-muted block">Min. Sinyal Aralığı (Mum)</span>
                <input
                  type="number"
                  step={1}
                  min={3}
                  max={40}
                  value={draft.min_signal_gap_bars}
                  onChange={(e) =>
                    setDraft({ ...draft, preset: "CUSTOM", min_signal_gap_bars: Number(e.target.value) || 8 })
                  }
                  className="w-full h-8 px-2.5 rounded-lg bg-[#0F141C] border border-[#1E2636] font-mono text-ink"
                />
              </label>

              <label className="space-y-1">
                <span className="text-[10px] text-muted block">SL ATR / TP2 R:R</span>
                <div className="grid grid-cols-2 gap-1">
                  <input
                    type="number"
                    step={0.05}
                    min={0.8}
                    max={3.0}
                    value={draft.sl_atr_mult}
                    onChange={(e) =>
                      setDraft({ ...draft, preset: "CUSTOM", sl_atr_mult: Number(e.target.value) || 1.35 })
                    }
                    className="w-full h-8 px-2 rounded-lg bg-[#0F141C] border border-[#1E2636] font-mono text-short"
                  />
                  <input
                    type="number"
                    step={0.1}
                    min={1.4}
                    max={6.0}
                    value={draft.tp2_rr_mult}
                    onChange={(e) =>
                      setDraft({ ...draft, preset: "CUSTOM", tp2_rr_mult: Number(e.target.value) || 2.75 })
                    }
                    className="w-full h-8 px-2 rounded-lg bg-[#0F141C] border border-[#1E2636] font-mono text-long"
                  />
                </div>
              </label>
            </div>

            <label className="flex items-center justify-between pt-1 cursor-pointer">
              <span className="text-[11px] text-ink">RSI &amp; ADX Yatay Gürültü Koruması</span>
              <input
                type="checkbox"
                checked={draft.noise_guard_enabled}
                onChange={(e) =>
                  setDraft({ ...draft, preset: "CUSTOM", noise_guard_enabled: e.target.checked })
                }
                className="accent-gold w-4 h-4"
              />
            </label>

            <button
              type="button"
              data-testid="buy-sell-save-manual-btn"
              onClick={saveManualSettings}
              className="w-full h-9 rounded-xl bg-gold/20 hover:bg-gold/30 border border-gold/60 text-gold font-bold text-xs transition-colors"
            >
              Manuel Ayarları Kaydet &amp; Uygula
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
