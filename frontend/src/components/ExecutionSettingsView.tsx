"use client";

import { useEffect, useState } from "react";
import { CheckCircle2, ChevronDown, ChevronUp, KeyRound, Save } from "lucide-react";
import { AccountAutonomyConfigPanel } from "@/components/AccountAutonomyConfigPanel";
import { LeverageBadge } from "@/components/LeverageBadge";
import { verifySecurityPinIfEnabled } from "@/components/mobile/MobileAppSettingsSheet";
import { SlideToKillSwitch } from "@/components/mobile/SlideToKillSwitch";
import { api } from "@/lib/api";
import type { BrokerType, GuardrailsConfig } from "@/lib/types";
import { useTerminalStore } from "@/store/useTerminalStore";

export function ExecutionSettingsView() {
  const { execution, locale, updateGuardrails, showToast } = useTerminalStore();
  const isTr = locale === "tr";
  const [guard, setGuard] = useState<GuardrailsConfig | null>(execution?.guardrails ?? null);
  const [brokerStatus, setBrokerStatus] = useState<Record<
    string,
    { connected: boolean; message: string }
  > | null>(null);

  const [groqKey, setGroqKey] = useState("");
  const [geminiKey, setGeminiKey] = useState("");
  const [xaiKey, setXaiKey] = useState("");
  const [customXWatchlist, setCustomXWatchlist] = useState(
    "@Tier10k, @WalterBloomberg, @WatcherGuru, @federalreserve, XAUUSD, Powell, CPI"
  );
  const [mt5Login, setMt5Login] = useState("");
  const [mt5Password, setMt5Password] = useState("");
  const [mt5Server, setMt5Server] = useState("XMGlobal-MT5 2");
  const [ccxtExchange, setCcxtExchange] = useState("binance");
  const [ccxtKey, setCcxtKey] = useState("");
  const [ccxtSecret, setCcxtSecret] = useState("");
  const [keyStatus, setKeyStatus] = useState<{
    groq_api_key_set?: boolean;
    gemini_api_key_set?: boolean;
    xai_api_key_set?: boolean;
    custom_x_watchlist?: string;
    x_stream_connected?: boolean;
    mt5_password_set?: boolean;
    ccxt_api_key_set?: boolean;
  }>({});
  const [showAdvancedLegacy, setShowAdvancedLegacy] = useState(false);

  useEffect(() => {
    if (execution?.guardrails) setGuard(execution.guardrails);
  }, [execution?.guardrails]);

  useEffect(() => {
    const onSpotlightPrepare = (ev: Event) => {
      const sp = (ev as CustomEvent<{ expand_advanced_legacy?: boolean }>).detail;
      if (sp?.expand_advanced_legacy) {
        setShowAdvancedLegacy(true);
      }
    };
    window.addEventListener("qe:spotlight-prepare", onSpotlightPrepare);
    return () => window.removeEventListener("qe:spotlight-prepare", onSpotlightPrepare);
  }, []);

  useEffect(() => {
    void api
      .get<{
        groq_api_key_set: boolean;
        gemini_api_key_set: boolean;
        xai_api_key_set?: boolean;
        custom_x_watchlist?: string;
        x_stream_connected?: boolean;
        mt5_login: string;
        mt5_password_set: boolean;
        mt5_server: string;
        ccxt_exchange: string;
        ccxt_api_key_set: boolean;
      }>("/api/settings")
      .then((s) => {
        setKeyStatus(s);
        if (s.mt5_login) setMt5Login(s.mt5_login);
        if (s.mt5_server) setMt5Server(s.mt5_server);
        if (s.ccxt_exchange) setCcxtExchange(s.ccxt_exchange);
        if (typeof s.custom_x_watchlist === "string" && s.custom_x_watchlist.trim()) {
          setCustomXWatchlist(s.custom_x_watchlist);
        }
      })
      .catch(() => {});
  }, []);

  const saveGuardrails = (e: React.FormEvent) => {
    e.preventDefault();
    if (!guard) return;
    void updateGuardrails(guard);
  };

  const saveApiAndBrokerKeys = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!verifySecurityPinIfEnabled("API Anahtarlarını Güncelle")) return;
    try {
      const payload: Record<string, unknown> = {
        mt5_login: mt5Login,
        mt5_server: mt5Server,
        ccxt_exchange: ccxtExchange,
        custom_x_watchlist: customXWatchlist,
      };
      if (groqKey) payload.groq_api_key = groqKey;
      if (geminiKey) payload.gemini_api_key = geminiKey;
      if (xaiKey) payload.xai_api_key = xaiKey;
      if (mt5Password) payload.mt5_password = mt5Password;
      if (ccxtKey) payload.ccxt_api_key = ccxtKey;
      if (ccxtSecret) payload.ccxt_api_secret = ccxtSecret;

      const updated = await api.put<typeof keyStatus>("/api/settings", payload);
      setKeyStatus(updated);
      setGroqKey("");
      setGeminiKey("");
      setXaiKey("");
      setMt5Password("");
      setCcxtKey("");
      setCcxtSecret("");
      showToast(isTr ? "AI ve Borsa anahtarları güncellendi" : "AI & Broker credentials updated in runtime", "ok");
    } catch (err) {
      showToast((err as Error).message, "err");
    }
  };

  const testBrokers = async () => {
    try {
      const res = await api.post<Record<string, { connected: boolean; message: string }>>(
        "/api/execution/brokers/test"
      );
      setBrokerStatus(res);
    } catch (err) {
      showToast((err as Error).message, "err");
    }
  };

  return (
    <div className="flex-1 overflow-y-auto p-3 sm:p-5 space-y-4 bg-canvas">
      <div>
        <h1 className="text-base sm:text-lg font-semibold text-ink">
          {isTr ? "Borsa Hesapları & Otonom İşlem Merkezi" : "Broker Accounts & Autonomous Execution Hub"}
        </h1>
        <p className="text-xs text-muted">
          {isTr
            ? "Tüm API bağlantıları, otonom bütçe tavanı, strateji yoğunluğu, işlem stili, piyasa kapsamı ve toplu/bireysel pozisyon limitleri tek panelde."
            : "Manage all exchange API links, budget ceilings, strategy presets, trading styles, and position limits in one unified hub."}
        </p>
      </div>

      {/* Unified Minimalist 4-Block Broker API & Autonomous Hub */}
      <AccountAutonomyConfigPanel scope="PRO" />

      {/* Collapsible Secondary Panel: Global Cost Calibration, Kill Switch & Groq/Gemini Keys */}
      <div className="rounded-lg bg-panel border border-hairline overflow-hidden">
        <button
          type="button"
          onClick={() => setShowAdvancedLegacy((v) => !v)}
          className="w-full px-4 py-2.5 flex items-center justify-between text-xs font-semibold text-muted hover:text-ink bg-elevated/30"
        >
          <span>
            {isTr
              ? "Gelişmiş Küresel Risk Kalkanları, Maliyet Modeli & AI Anahtarları (Groq / Gemini)"
              : "Advanced Global Guardrails, Fee Model & AI Keys (Groq / Gemini)"}
          </span>
          {showAdvancedLegacy ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
        </button>
      </div>

      {showAdvancedLegacy && (
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Risk Guardrails Form */}
        {guard && (
          <form
            onSubmit={saveGuardrails}
            className="p-4 rounded bg-panel border border-hairline space-y-4"
          >
            <div className="space-y-2">
              <span className="text-sm font-semibold text-ink block">
                {isTr ? "İşlem Risk Kalkanları" : "Execution Risk Guardrails"}
              </span>
              <SlideToKillSwitch
                active={guard.kill_switch_active}
                onConfirmToggle={() =>
                  setGuard({ ...guard, kill_switch_active: !guard.kill_switch_active })
                }
              />
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
              <label className="space-y-1">
                <span className="text-muted">{isTr ? "Aktif İşlem Borsası" : "Active Execution Broker"}</span>
                <select
                  value={guard.active_broker === "PAPER" ? "XM_MT5" : guard.active_broker}
                  onChange={(e) =>
                    setGuard({ ...guard, active_broker: e.target.value as BrokerType })
                  }
                  className="w-full h-8 px-2 rounded bg-canvas border border-hairline text-ink font-mono"
                >
                  <option value="XM_MT5">{isTr ? "XM MetaTrader 5 (Canlı)" : "XM MetaTrader 5"}</option>
                  <option value="CCXT">CCXT (Binance / Bybit / OKX)</option>
                </select>
              </label>

              <label className="space-y-1">
                <span className="text-muted">{isTr ? "Min Oto-İşlem Skoru" : "Min Auto-Exec Score"}</span>
                <input
                  type="number"
                  min={60}
                  max={100}
                  value={guard.min_confidence_exec}
                  onChange={(e) =>
                    setGuard({ ...guard, min_confidence_exec: Number(e.target.value) })
                  }
                  className="w-full h-8 px-2 rounded bg-canvas border border-hairline text-ink font-mono"
                />
              </label>

              <label className="space-y-1">
                <span className="text-muted">{isTr ? "İşlem Başı Maks. Risk (%)" : "Max Risk / Trade (%)"}</span>
                <input
                  type="number"
                  step="0.1"
                  min="0.1"
                  max="5"
                  value={guard.max_risk_per_trade_pct}
                  onChange={(e) =>
                    setGuard({ ...guard, max_risk_per_trade_pct: Number(e.target.value) })
                  }
                  className="w-full h-8 px-2 rounded bg-canvas border border-hairline text-ink font-mono"
                />
              </label>

              <label className="space-y-1">
                <span className="text-muted">{isTr ? "Maks. Günlük Düşüş (%)" : "Max Daily Drawdown (%)"}</span>
                <input
                  type="number"
                  step="0.5"
                  min="0.5"
                  max="15"
                  value={guard.max_daily_drawdown_pct}
                  onChange={(e) =>
                    setGuard({ ...guard, max_daily_drawdown_pct: Number(e.target.value) })
                  }
                  className="w-full h-8 px-2 rounded bg-canvas border border-hairline text-ink font-mono"
                />
              </label>

              <label className="space-y-1">
                <span className="text-muted flex items-center justify-between">
                  <span>{isTr ? "Maks. Açık Pozisyon (Boş = Sınırsız)" : "Max Open Positions (Blank = Unlimited)"}</span>
                  <span className="font-mono text-[10px] text-long">
                    {guard.max_open_positions == null || guard.max_open_positions <= 0
                      ? isTr ? "Sınırsız" : "Unlimited"
                      : guard.max_open_positions}
                  </span>
                </span>
                <input
                  type="number"
                  min={1}
                  max={500}
                  placeholder={isTr ? "Sınırsız" : "Unlimited"}
                  value={guard.max_open_positions ?? ""}
                  onChange={(e) => {
                    const rawVal = e.target.value.trim();
                    const parsed = rawVal === "" ? null : Math.floor(Number(rawVal));
                    setGuard({
                      ...guard,
                      max_open_positions: parsed == null || parsed <= 0 ? null : Math.min(500, parsed),
                    });
                  }}
                  className="w-full h-8 px-2 rounded bg-canvas border border-hairline text-ink font-mono placeholder:text-muted/60"
                />
              </label>

              <label className="space-y-1">
                <span className="text-muted flex items-center justify-between">
                  <span>{isTr ? "Maksimum Kaldıraç Limiti (X)" : "Max Leverage Cap (X)"}</span>
                  <LeverageBadge leverage={guard.max_leverage ?? 20} locale={locale} />
                </span>
                <input
                  type="number"
                  min={1}
                  max={50}
                  value={guard.max_leverage ?? 20}
                  onChange={(e) =>
                    setGuard({
                      ...guard,
                      max_leverage: Math.max(1, Math.min(50, Number(e.target.value) || 1)),
                    })
                  }
                  className="w-full h-8 px-2 rounded bg-canvas border border-hairline text-ink font-mono"
                />
              </label>

              <label className="space-y-1">
                <span className="text-muted">{isTr ? "Varsayılan Kaldıraç Modu" : "Default Leverage Mode"}</span>
                <select
                  value={guard.default_leverage_mode ?? "AUTO"}
                  onChange={(e) =>
                    setGuard({
                      ...guard,
                      default_leverage_mode: e.target.value as NonNullable<GuardrailsConfig["default_leverage_mode"]>,
                    })
                  }
                  className="w-full h-8 px-2 rounded bg-canvas border border-hairline text-ink font-mono"
                >
                  <option value="AUTO">{isTr ? "Oto-Güvenli (SL Tamponlu)" : "Auto-Safe (SL Buffer)"}</option>
                  <option value="3">3x</option>
                  <option value="5">5x</option>
                  <option value="10">10x</option>
                  <option value="20">20x</option>
                </select>
              </label>

              <label className="space-y-1">
                <span className="text-muted">{isTr ? "XM MT5 Hesap Kaldıracı" : "XM MT5 Account Leverage"}</span>
                <select
                  value={guard.mt5_account_leverage ?? 200}
                  onChange={(e) =>
                    setGuard({
                      ...guard,
                      mt5_account_leverage: Number(e.target.value) as 100 | 200 | 500,
                    })
                  }
                  className="w-full h-8 px-2 rounded bg-canvas border border-hairline text-ink font-mono"
                >
                  <option value={100}>1:100</option>
                  <option value={200}>1:200</option>
                  <option value={500}>1:500</option>
                </select>
              </label>

              <div className="flex flex-col justify-end gap-1.5">
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={guard.auto_execute_enabled}
                    onChange={(e) =>
                      setGuard({ ...guard, auto_execute_enabled: e.target.checked })
                    }
                  />
                  <span className="text-ink">
                    {isTr ? "Onaylı Sinyallerde Oto-İşlem (≥75)" : "Auto-Execute Qualified (≥75)"}
                  </span>
                </label>
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={guard.news_guard_block}
                    onChange={(e) =>
                      setGuard({ ...guard, news_guard_block: e.target.checked })
                    }
                  />
                  <span className="text-ink">
                    {isTr ? "Kırmızı Haberlerde Engelle" : "Block on Red-Folder News"}
                  </span>
                </label>
              </div>
            </div>

            {/* Institutional Discipline & RealCostModel Settings */}
            <div className="pt-3 border-t border-hairline space-y-3">
              <div className="text-[11px] font-semibold text-gold uppercase tracking-wider">
                {isTr ? "Kurumsal Disiplin & Gerçekçi Maliyet Modeli" : "Institutional Discipline & Real Cost Model"}
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 text-xs">
                <label className="flex items-center gap-2 cursor-pointer p-2 rounded bg-canvas border border-hairline">
                  <input
                    type="checkbox"
                    checked={guard.a_plus_only_mode ?? false}
                    onChange={(e) => setGuard({ ...guard, a_plus_only_mode: e.target.checked })}
                  />
                  <span className="text-ink leading-tight">
                    {isTr ? "Sadece A+ Kurulumlar (Günlük 3–8 Yüksek Kalite)" : "A+ Only (3-8/day)"}
                  </span>
                </label>
                <label className="flex items-center gap-2 cursor-pointer p-2 rounded bg-canvas border border-hairline">
                  <input
                    type="checkbox"
                    checked={guard.focus_pairs_only ?? true}
                    onChange={(e) => setGuard({ ...guard, focus_pairs_only: e.target.checked })}
                  />
                  <span className="text-ink leading-tight">
                    {isTr ? "Odak Pariteler (Karantinayı Engelle)" : "Focus Pairs Only"}
                  </span>
                </label>
                <label className="flex items-center gap-2 cursor-pointer p-2 rounded bg-canvas border border-hairline">
                  <input
                    type="checkbox"
                    checked={guard.graduated_live_ramp ?? true}
                    onChange={(e) => setGuard({ ...guard, graduated_live_ramp: e.target.checked })}
                  />
                  <span className="text-ink leading-tight">
                    {isTr
                      ? `Kademeli Canlı Geçiş (${Math.min(30, guard.live_executions_completed ?? 0)}/30 ≤%0.5 & 5x)`
                      : `Live Ramp (${Math.min(30, guard.live_executions_completed ?? 0)}/30)`}
                  </span>
                </label>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-xs">
                <label className="space-y-1">
                  <span className="text-muted text-[11px]">{isTr ? "Kripto Komisyon (%)" : "Crypto Fee (%)"}</span>
                  <input
                    type="number"
                    step="0.01"
                    min="0"
                    max="0.5"
                    value={guard.crypto_roundtrip_fee_pct ?? 0.08}
                    onChange={(e) => setGuard({ ...guard, crypto_roundtrip_fee_pct: Number(e.target.value) })}
                    className="w-full h-7 px-2 rounded bg-canvas border border-hairline text-ink font-mono"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-muted text-[11px]">{isTr ? "Kripto Kayma (%)" : "Crypto Slip (%)"}</span>
                  <input
                    type="number"
                    step="0.005"
                    min="0"
                    max="0.5"
                    value={guard.crypto_slippage_pct ?? 0.025}
                    onChange={(e) => setGuard({ ...guard, crypto_slippage_pct: Number(e.target.value) })}
                    className="w-full h-7 px-2 rounded bg-canvas border border-hairline text-ink font-mono"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-muted text-[11px]">{isTr ? "Altın Spread ($)" : "Gold Spread ($)"}</span>
                  <input
                    type="number"
                    step="0.05"
                    min="0.05"
                    max="2"
                    value={guard.gold_spread_usd ?? 0.35}
                    onChange={(e) => setGuard({ ...guard, gold_spread_usd: Number(e.target.value) })}
                    className="w-full h-7 px-2 rounded bg-canvas border border-hairline text-ink font-mono"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-muted text-[11px]">{isTr ? "Forex Spread (pip)" : "FX Spread (pips)"}</span>
                  <input
                    type="number"
                    step="0.1"
                    min="0.1"
                    max="5"
                    value={guard.fx_spread_pips ?? 1.1}
                    onChange={(e) => setGuard({ ...guard, fx_spread_pips: Number(e.target.value) })}
                    className="w-full h-7 px-2 rounded bg-canvas border border-hairline text-ink font-mono"
                  />
                </label>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="submit"
                className="h-8 px-3 rounded bg-long/20 hover:bg-long/30 border border-long/40 text-long text-xs font-semibold flex items-center gap-1.5"
              >
                <Save className="w-3.5 h-3.5" />
                <span>{isTr ? "Kalkanları Kaydet" : "Save Guardrails"}</span>
              </button>
              <button
                type="button"
                onClick={() => void testBrokers()}
                className="h-8 px-3 rounded bg-elevated hover:bg-hairline border border-hairline text-ink text-xs font-medium"
              >
                {isTr ? "Borsa Bağlantılarını Test Et" : "Test Broker Links"}
              </button>
            </div>

            {brokerStatus && (
              <div className="space-y-1.5 pt-2 border-t border-hairline text-[11px]">
                {Object.entries(brokerStatus).map(([k, v]) => (
                  <div key={k} className="flex items-center justify-between gap-2">
                    <span className="font-mono uppercase text-muted">{k}</span>
                    <span className={v.connected ? "text-long" : "text-gold"}>{v.message}</span>
                  </div>
                ))}
              </div>
            )}
          </form>
        )}

        {/* AI & Broker Keys Form */}
        <form
          data-ai-target="runtime-keys-panel"
          onSubmit={saveApiAndBrokerKeys}
          className="p-4 rounded bg-panel border border-hairline space-y-3.5"
        >
          <div className="flex items-center gap-2">
            <KeyRound className="w-4 h-4 text-gold" />
            <span className="text-sm font-semibold text-ink">
              {isTr ? "AI İstihbarat & Borsa Anahtarları" : "AI Intelligence & Broker Credentials"}
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
            <label className="space-y-1">
              <span className="text-muted flex justify-between">
                <span>{isTr ? "Groq API Anahtarı (Ücretsiz)" : "Groq API Key (Free Tier)"}</span>
                {keyStatus.groq_api_key_set && <CheckCircle2 className="w-3.5 h-3.5 text-long" />}
              </span>
              <input
                type="password"
                value={groqKey}
                onChange={(e) => setGroqKey(e.target.value)}
                placeholder={isTr ? "gsk_... (opsiyonel)" : "gsk_... (optional)"}
                className="w-full h-8 px-2.5 rounded bg-canvas border border-hairline font-mono text-ink"
              />
            </label>

            <label className="space-y-1">
              <span className="text-muted flex justify-between">
                <span>{isTr ? "Google Gemini API Anahtarı" : "Google Gemini API Key"}</span>
                {keyStatus.gemini_api_key_set && <CheckCircle2 className="w-3.5 h-3.5 text-long" />}
              </span>
              <input
                type="password"
                value={geminiKey}
                onChange={(e) => setGeminiKey(e.target.value)}
                placeholder={isTr ? "AIza... (opsiyonel)" : "AIza... (optional)"}
                className="w-full h-8 px-2.5 rounded bg-canvas border border-hairline font-mono text-ink"
              />
            </label>

            <label className="space-y-1">
              <span className="text-muted flex justify-between">
                <span>{isTr ? "xAI Grok / X API Anahtarı (Opsiyonel)" : "xAI Grok / X API Key (Optional)"}</span>
                {keyStatus.xai_api_key_set && <CheckCircle2 className="w-3.5 h-3.5 text-long" />}
              </span>
              <input
                type="password"
                data-testid="xai-api-key-input"
                value={xaiKey}
                onChange={(e) => setXaiKey(e.target.value)}
                placeholder={isTr ? "xai-... (dahili canlı X akışına ek)" : "xai-... (optional extra X layer)"}
                className="w-full h-8 px-2.5 rounded bg-canvas border border-hairline font-mono text-ink"
              />
            </label>

            <label className="space-y-1">
              <span className="text-muted flex justify-between">
                <span>{isTr ? "Takip Edilen Özel X Hesapları & Kelimeler" : "Custom X Handles & Keywords"}</span>
                <span className="text-[10px] font-mono text-long">𝕏 Canlı</span>
              </span>
              <input
                data-testid="custom-x-watchlist-input"
                value={customXWatchlist}
                onChange={(e) => setCustomXWatchlist(e.target.value)}
                placeholder="@elonmusk, @federalreserve, XAUUSD, Powell, CPI..."
                className="w-full h-8 px-2.5 rounded bg-canvas border border-hairline font-mono text-ink"
              />
            </label>

            <label className="space-y-1">
              <span className="text-muted">{isTr ? "XM MT5 Giriş No" : "XM MT5 Login ID"}</span>
              <input
                value={mt5Login}
                onChange={(e) => setMt5Login(e.target.value)}
                placeholder={isTr ? "ör. 80412991" : "e.g. 80412991"}
                className="w-full h-8 px-2.5 rounded bg-canvas border border-hairline font-mono text-ink"
              />
            </label>

            <label className="space-y-1">
              <span className="text-muted">{isTr ? "XM MT5 Sunucu" : "XM MT5 Server"}</span>
              <input
                value={mt5Server}
                onChange={(e) => setMt5Server(e.target.value)}
                placeholder="XMGlobal-MT5 2"
                className="w-full h-8 px-2.5 rounded bg-canvas border border-hairline font-mono text-ink"
              />
            </label>

            <label className="space-y-1 sm:col-span-2">
              <span className="text-muted flex justify-between">
                <span>{isTr ? "XM MT5 Şifre" : "XM MT5 Password"}</span>
                {keyStatus.mt5_password_set && <CheckCircle2 className="w-3.5 h-3.5 text-long" />}
              </span>
              <input
                type="password"
                value={mt5Password}
                onChange={(e) => setMt5Password(e.target.value)}
                placeholder={isTr ? "Mevcut şifreyi korumak için boş bırakın" : "Leave blank to keep existing"}
                className="w-full h-8 px-2.5 rounded bg-canvas border border-hairline font-mono text-ink"
              />
            </label>

            <label className="space-y-1">
              <span className="text-muted">{isTr ? "CCXT Borsası" : "CCXT Exchange"}</span>
              <input
                value={ccxtExchange}
                onChange={(e) => setCcxtExchange(e.target.value)}
                className="w-full h-8 px-2.5 rounded bg-canvas border border-hairline font-mono text-ink"
              />
            </label>

            <label className="space-y-1">
              <span className="text-muted flex justify-between">
                <span>{isTr ? "CCXT API Anahtarı" : "CCXT API Key"}</span>
                {keyStatus.ccxt_api_key_set && <CheckCircle2 className="w-3.5 h-3.5 text-long" />}
              </span>
              <input
                type="password"
                value={ccxtKey}
                onChange={(e) => setCcxtKey(e.target.value)}
                placeholder={isTr ? "Borsa API Anahtarı" : "Exchange API Key"}
                className="w-full h-8 px-2.5 rounded bg-canvas border border-hairline font-mono text-ink"
              />
            </label>

            <label className="space-y-1 sm:col-span-2">
              <span className="text-muted">{isTr ? "CCXT API Gizli Anahtarı" : "CCXT API Secret"}</span>
              <input
                type="password"
                value={ccxtSecret}
                onChange={(e) => setCcxtSecret(e.target.value)}
                placeholder={isTr ? "Borsa API Secret" : "Exchange API Secret"}
                className="w-full h-8 px-2.5 rounded bg-canvas border border-hairline font-mono text-ink"
              />
            </label>
          </div>

          <button
            type="submit"
            className="h-8 px-3 rounded bg-elevated hover:bg-hairline border border-hairline text-ink text-xs font-semibold flex items-center gap-1.5"
          >
            <Save className="w-3.5 h-3.5 text-gold" />
            <span>{isTr ? "Anahtarları Uygula" : "Apply Runtime Keys"}</span>
          </button>
        </form>
      </div>
      )}
    </div>
  );
}
