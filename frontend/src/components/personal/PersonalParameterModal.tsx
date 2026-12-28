"use client";

import { useEffect, useRef, useState } from "react";
import { LocaleNumberInput } from "@/lib/num";
import { Eye, EyeOff, Plus, Save, SlidersHorizontal, Trash2, X } from "lucide-react";
import type {
  IndicatorType,
  PersonalConfig,
  PersonalIndicatorInstance,
  PersonalStrategyParams,
} from "@/lib/personalApi";

const INDICATOR_LABELS: Record<IndicatorType, string> = {
  EMA: "EMA (Üssel Ort.)",
  SMA: "SMA (Basit Ort.)",
  SUPERTREND: "Supertrend",
  RSI: "RSI Osilatörü",
  RSI_BANDS: "RSI Bantları Kanalı",
  BOLLINGER: "Bollinger Bantları",
  STOCH_RSI: "Stoch RSI",
  MACD: "MACD",
  VWAP: "VWAP (Seans Ort.)",
  ATR: "ATR Volatilite",
  SMC_OB: "SMC Emir Blokları (OB)",
  SMC_FVG: "SMC FVG Boşlukları",
  SMC_LIQ: "SMC Likidite Seviyeleri",
};

const MA_COLORS = ["#38BDF8", "#D4A84B", "#A78BFA", "#00C896", "#F59E0B", "#FB7185"];

const DEFAULT_PARAM_STRATEGY: PersonalStrategyParams = {
  min_rr: 1.65,
  sl_atr_mult: 1.35,
  tp1_rr_mult: 1.65,
  tp2_rr_mult: 2.75,
  sensitivity: "BALANCED",
  max_fee_erosion_pct: 15,
  rsi_exhaust_period: 4,
  rsi_overbought: 78,
  rsi_oversold: 22,
};

export function PersonalParameterModal({
  open,
  config,
  onClose,
  onSave,
}: {
  open: boolean;
  config: PersonalConfig;
  onClose: () => void;
  onSave: (patch: Partial<PersonalConfig>) => Promise<void>;
}) {
  const [tab, setTab] = useState<"indicators" | "strategy">("indicators");
  const [indicators, setIndicators] = useState<PersonalIndicatorInstance[]>(config.indicators_config || []);
  const [strategy, setStrategy] = useState<PersonalStrategyParams>({
    ...DEFAULT_PARAM_STRATEGY,
    ...(config.strategy_params || {}),
  });
  const [newMaType, setNewMaType] = useState<"EMA" | "SMA">("EMA");
  const [newMaPeriod, setNewMaPeriod] = useState<number>(50);
  const [newMaColor, setNewMaColor] = useState<string>("#A78BFA");
  const [saving, setSaving] = useState(false);
  const prevOpenRef = useRef(false);

  useEffect(() => {
    if (open && !prevOpenRef.current) {
      setIndicators(config.indicators_config || []);
      setStrategy({ ...DEFAULT_PARAM_STRATEGY, ...(config.strategy_params || {}) });
    }
    prevOpenRef.current = open;
  }, [open, config]);

  if (!open) return null;

  const updateInd = (id: string, fn: (item: PersonalIndicatorInstance) => PersonalIndicatorInstance) => {
    setIndicators((prev) => prev.map((it) => (it.id === id ? fn(it) : it)));
  };

  const addMovingAverage = () => {
    const cleanPer = Math.max(2, Math.min(500, Math.round(newMaPeriod || 20)));
    const newItem: PersonalIndicatorInstance = {
      id: `${newMaType.toLowerCase()}-${cleanPer}-${Date.now().toString(36).slice(-4)}`,
      type: newMaType,
      enabled: true,
      params: { period: cleanPer },
      color: newMaColor,
    };
    setIndicators((prev) => [newItem, ...prev.slice(0, 22)]);
  };

  const removeIndicator = (id: string) => {
    setIndicators((prev) => prev.filter((i) => i.id !== id));
  };

  const handleApply = async () => {
    setSaving(true);
    try {
      await onSave({
        indicators_config: indicators,
        strategy_params: strategy,
      });
      onClose();
    } finally {
      setSaving(false);
    }
  };

  return (
    <div
      onClick={onClose}
      className="fixed inset-0 z-50 bg-black/70 backdrop-blur-[2px] flex items-end sm:items-center justify-center p-0 sm:p-3"
    >
      <div
        data-testid="personal-param-modal"
        onClick={(e) => e.stopPropagation()}
        className="w-full sm:w-[min(640px,96vw)] max-h-[88dvh] rounded-t-2xl sm:rounded-xl bg-[#0F141C] border-t sm:border border-[#253044] shadow-2xl flex flex-col overflow-hidden pb-[env(safe-area-inset-bottom)]"
      >
        <div className="sm:hidden w-10 h-1 rounded-full bg-[#2B384E] mx-auto mt-2 shrink-0" />
        {/* Header */}
        <div className="h-11 sm:h-12 px-4 border-b border-[#1E2636] bg-[#0B0F17] flex items-center justify-between shrink-0">
          <div className="flex items-center gap-2 text-xs sm:text-sm font-semibold text-gold">
            <SlidersHorizontal className="w-4 h-4" />
            <span>Parametre &amp; İndikatör Oluşturucu</span>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg hover:bg-[#151C26] text-muted hover:text-ink"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* 2-Tab Bar */}
        <div className="px-4 py-2 border-b border-[#1E2636] bg-[#090D14] flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            onClick={() => setTab("indicators")}
            className={`h-8 px-3 rounded-lg border text-xs font-semibold transition-colors ${
              tab === "indicators"
                ? "bg-[#151C26] border-gold text-gold"
                : "bg-transparent border-transparent text-muted hover:text-ink"
            }`}
          >
            📈 Grafik İndikatörleri ({indicators.filter((i) => i.enabled).length})
          </button>
          <button
            type="button"
            onClick={() => setTab("strategy")}
            className={`h-8 px-3 rounded-lg border text-xs font-semibold transition-colors ${
              tab === "strategy"
                ? "bg-[#151C26] border-gold text-gold"
                : "bg-transparent border-transparent text-muted hover:text-ink"
            }`}
          >
            🎯 Strateji Kuralları
          </button>
        </div>

        {/* Scrollable Body */}
        <div className="flex-1 overflow-y-auto p-4 space-y-3 text-xs">
          {tab === "indicators" ? (
            <>
              {/* Add Multi-Instance EMA / SMA Builder */}
              <div className="p-3 rounded-xl bg-[#080B0F] border border-[#1E2636] space-y-2">
                <div className="text-[11px] font-semibold text-ink">
                  Özel Hareketli Ortalama Ekle (EMA / SMA)
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <select
                    value={newMaType}
                    onChange={(e) => setNewMaType(e.target.value as "EMA" | "SMA")}
                    className="h-8 px-2.5 rounded-lg bg-[#0F141C] border border-[#1E2636] font-mono text-ink"
                  >
                    <option value="EMA">EMA</option>
                    <option value="SMA">SMA</option>
                  </select>
                  <input
                    type="number"
                    min={2}
                    max={500}
                    data-testid="new-ma-period-input"
                    value={newMaPeriod}
                    onChange={(e) => setNewMaPeriod(Number(e.target.value))}
                    className="w-24 h-8 px-2.5 rounded-lg bg-[#0F141C] border border-[#1E2636] font-mono text-ink"
                  />
                  <div className="flex items-center gap-1">
                    {MA_COLORS.map((c) => (
                      <button
                        key={c}
                        type="button"
                        onClick={() => setNewMaColor(c)}
                        className={`w-5 h-5 rounded-full border-2 ${
                          newMaColor === c ? "border-white scale-110" : "border-transparent"
                        }`}
                        style={{ backgroundColor: c }}
                      />
                    ))}
                  </div>
                  <button
                    type="button"
                    data-testid="add-ma-btn"
                    onClick={addMovingAverage}
                    className="ml-auto h-8 px-3 rounded-lg bg-gold/15 hover:bg-gold/25 border border-gold/50 text-gold font-semibold inline-flex items-center gap-1"
                  >
                    <Plus className="w-3.5 h-3.5" />
                    <span>Ekle</span>
                  </button>
                </div>
              </div>

              {/* Editable Indicator Instances */}
              <div className="space-y-1.5">
                {indicators.map((ind) => (
                  <div
                    key={ind.id}
                    data-testid={`indicator-row-${ind.id}`}
                    className="p-2.5 rounded-xl bg-[#080B0F] border border-[#1E2636] flex flex-wrap items-center justify-between gap-2"
                  >
                    <div className="flex items-center gap-2 min-w-0">
                      <button
                        type="button"
                        onClick={() => updateInd(ind.id, (it) => ({ ...it, enabled: !it.enabled }))}
                        className={`w-7 h-7 rounded-lg border flex items-center justify-center shrink-0 ${
                          ind.enabled
                            ? "bg-long/15 border-long/50 text-long"
                            : "bg-[#0F141C] border-[#1E2636] text-muted"
                        }`}
                        title={ind.enabled ? "Gizle" : "Göster"}
                      >
                        {ind.enabled ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
                      </button>
                      <span
                        className="w-2.5 h-2.5 rounded-full shrink-0"
                        style={{ backgroundColor: ind.color }}
                      />
                      <span className={`font-medium truncate ${ind.enabled ? "text-ink" : "text-muted"}`}>
                        {INDICATOR_LABELS[ind.type] || ind.type}
                      </span>
                    </div>

                    <div className="flex flex-wrap items-center gap-1.5 ml-auto font-mono">
                      {Object.entries(ind.params || {}).map(([pKey, pVal]) => (
                        <label key={pKey} className="inline-flex items-center gap-1 text-[10px] text-muted">
                          <span>{pKey}:</span>
                          <LocaleNumberInput
                            value={Number(pVal)}
                            onValueChange={(num) => {
                              updateInd(ind.id, (it) => ({
                                ...it,
                                params: { ...it.params, [pKey]: Number.isFinite(num) ? num : pVal },
                              }));
                            }}
                            inputMode={pKey === "multiplier" || pKey === "std" ? "decimal" : "numeric"}
                            className="w-14 h-7 px-1.5 rounded bg-[#0F141C] border border-[#1E2636] text-ink text-center"
                          />
                        </label>
                      ))}

                      {(ind.type === "EMA" || ind.type === "SMA") && (
                        <button
                          type="button"
                          onClick={() => removeIndicator(ind.id)}
                          className="w-7 h-7 rounded-lg hover:bg-short/15 text-muted hover:text-short flex items-center justify-center"
                          title="Kaldır"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </>
          ) : (
            <div className="space-y-3">
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                <label className="p-2.5 rounded-xl bg-[#080B0F] border border-[#1E2636] space-y-1">
                  <span className="text-[11px] text-muted block">Minimum R:R Eşiği (1.2 – 4.0)</span>
                  <LocaleNumberInput
                    value={strategy.min_rr}
                    onValueChange={(v) => setStrategy((s) => ({ ...s, min_rr: v }))}
                    minVal={1.2}
                    maxVal={4.0}
                    fallbackOnBlur={1.65}
                    className="w-full h-8 px-2 rounded bg-[#0F141C] border border-[#1E2636] font-mono text-ink"
                  />
                </label>

                <label className="p-2.5 rounded-xl bg-[#080B0F] border border-[#1E2636] space-y-1">
                  <span className="text-[11px] text-muted block">SL ATR Çarpanı (0.8 – 3.0)</span>
                  <LocaleNumberInput
                    value={strategy.sl_atr_mult}
                    onValueChange={(v) => setStrategy((s) => ({ ...s, sl_atr_mult: v }))}
                    minVal={0.8}
                    maxVal={3.0}
                    fallbackOnBlur={1.35}
                    className="w-full h-8 px-2 rounded bg-[#0F141C] border border-[#1E2636] font-mono text-ink"
                  />
                </label>

                <label className="p-2.5 rounded-xl bg-[#080B0F] border border-[#1E2636] space-y-1">
                  <span className="text-[11px] text-muted block">TP1 R:R Çarpanı</span>
                  <LocaleNumberInput
                    value={strategy.tp1_rr_mult}
                    onValueChange={(v) => setStrategy((s) => ({ ...s, tp1_rr_mult: v }))}
                    minVal={1.0}
                    maxVal={3.5}
                    fallbackOnBlur={1.65}
                    className="w-full h-8 px-2 rounded bg-[#0F141C] border border-[#1E2636] font-mono text-ink"
                  />
                </label>

                <label className="p-2.5 rounded-xl bg-[#080B0F] border border-[#1E2636] space-y-1">
                  <span className="text-[11px] text-muted block">TP2 R:R Çarpanı</span>
                  <LocaleNumberInput
                    value={strategy.tp2_rr_mult}
                    onValueChange={(v) => setStrategy((s) => ({ ...s, tp2_rr_mult: v }))}
                    minVal={1.6}
                    maxVal={6.0}
                    fallbackOnBlur={2.75}
                    className="w-full h-8 px-2 rounded bg-[#0F141C] border border-[#1E2636] font-mono text-ink"
                  />
                </label>

                <label className="p-2.5 rounded-xl bg-[#080B0F] border border-[#1E2636] space-y-1">
                  <span className="text-[11px] text-muted block">Sinyal Hassasiyeti</span>
                  <select
                    value={strategy.sensitivity}
                    onChange={(e) =>
                      setStrategy((s) => ({
                        ...s,
                        sensitivity: e.target.value as PersonalStrategyParams["sensitivity"],
                      }))
                    }
                    className="w-full h-8 px-2 rounded bg-[#0F141C] border border-[#1E2636] font-mono text-ink"
                  >
                    <option value="CONSERVATIVE">Muhafazakâr (Seçici)</option>
                    <option value="BALANCED">Dengeli (Önerilen)</option>
                    <option value="SENSITIVE">Hassas (Daha Sık)</option>
                  </select>
                </label>

                <label className="p-2.5 rounded-xl bg-[#080B0F] border border-[#1E2636] space-y-1">
                  <span className="text-[11px] text-muted block">Maks. Komisyon Erozyonu %</span>
                  <input
                    type="number"
                    step={1}
                    min={5}
                    max={30}
                    value={strategy.max_fee_erosion_pct}
                    onChange={(e) =>
                      setStrategy((s) => ({ ...s, max_fee_erosion_pct: Number(e.target.value) || 15 }))
                    }
                    className="w-full h-8 px-2 rounded bg-[#0F141C] border border-[#1E2636] font-mono text-ink"
                  />
                </label>
              </div>
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="px-4 py-3 border-t border-[#1E2636] bg-[#0B0F17] flex items-center justify-between gap-2 shrink-0">
          <span className="text-[11px] text-muted truncate">
            Değişiklikler yalnızca Kişisel Alan sinyallerine ve testlerine uygulanır.
          </span>
          <button
            type="button"
            data-testid="save-params-btn"
            disabled={saving}
            onClick={() => void handleApply()}
            className="h-8 px-4 rounded-lg bg-gold hover:bg-gold/90 text-canvas text-xs font-bold inline-flex items-center gap-1.5 whitespace-nowrap disabled:opacity-50"
          >
            <Save className="w-3.5 h-3.5" />
            <span>{saving ? "Kaydediliyor..." : "Uygula & Kaydet"}</span>
          </button>
        </div>
      </div>
    </div>
  );
}
