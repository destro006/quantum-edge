"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import {
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Plus,
  RefreshCw,
  Save,
  Shield,
  Trash2,
  Zap,
} from "lucide-react";
import {
  accountsApi,
  type AccountProfile,
  type AccountScope,
  type AccountSymbolOption,
  type AccountUpsertPayload,
  type ExchangeId,
  type IntensityPresetId,
  type MarketScopeId,
  type PositionLimitMode,
  type StyleId,
} from "@/lib/accountsApi";

const EXCHANGES: { id: ExchangeId; label: string }[] = [
  { id: "XM_MT5", label: "XM MT5" },
  { id: "BINANCE_FUTURES", label: "Binance Futures" },
  { id: "BYBIT", label: "Bybit" },
  { id: "OKX", label: "OKX" },
  { id: "PAPER", label: "Test (Paper)" },
];

const PRESETS: { id: IntensityPresetId; label: string; sub: string }[] = [
  { id: "SNIPER", label: "KESKİN NİŞANCI", sub: "Nadir · ≥88 · 1:3.0 · 30dk" },
  { id: "BALANCED", label: "DENGELİ", sub: "Önerilen · ≥78 · 1:2.2 · 15dk" },
  { id: "ACTIVE", label: "AKTİF", sub: "Sık · ≥68 · 1:1.6 · 5dk" },
];

const STYLE_PILLS: { id: StyleId; label: string }[] = [
  { id: "SCALP", label: "Scalp (1D–5D)" },
  { id: "INTRADAY", label: "Gün İçi (15D–1S)" },
  { id: "SWING", label: "Swing (4S–1G)" },
];

const MARKET_PILLS: { id: MarketScopeId; label: string }[] = [
  { id: "ALL", label: "Tüm Piyasalar" },
  { id: "CRYPTO", label: "Kripto" },
  { id: "METALS", label: "Altın / Emtia" },
  { id: "FOREX", label: "Forex Majörler" },
  { id: "INDICES", label: "Endeksler" },
  { id: "CUSTOM", label: "Özel Seçim" },
];

const LEVERAGE_PILLS: { value: number | null; label: string }[] = [
  { value: null, label: "Oto-Güvenli" },
  { value: 3, label: "3x" },
  { value: 5, label: "5x" },
  { value: 10, label: "10x" },
  { value: 20, label: "20x" },
];

function emptyDraft(scope: AccountScope): AccountUpsertPayload {
  return {
    scope,
    label: scope === "PERSONAL" ? "Kişisel Borsa Hesabım" : "Yeni Otonom Hesap",
    exchange: "BINANCE_FUTURES",
    credentials: { mt5_server: "XMGlobal-MT5 2", sandbox: false },
    is_autonomous_enabled: false,
    intensity_preset: "BALANCED",
    allowed_styles: ["SCALP", "INTRADAY"],
    market_scope: scope === "PERSONAL" ? "CUSTOM" : "ALL",
    custom_symbols: scope === "PERSONAL" ? ["XAUUSD", "ETH/USDT", "BTC/USDT"] : [],
    focus_pairs_only: true,
    budget_mode: "FIXED_USD",
    budget_value: 1500,
    risk_mode: "RISK_PCT",
    risk_value: 1.0,
    max_leverage: 5,
    position_limit_mode: "GLOBAL",
    position_limit_count: 5,
    global_safety_cap: null,
    daily_loss_limit_pct: 5,
    block_same_direction_duplicate: true,
    block_quarantined_pairs: true,
    news_shield_enabled: true,
    wallet_balance_usd: 10000,
  };
}

function profileToDraft(acct: AccountProfile): AccountUpsertPayload {
  return {
    scope: acct.scope,
    label: acct.label,
    exchange: acct.exchange,
    credentials: {
      mt5_login: acct.credentials_masked.mt5_login || "",
      mt5_server: acct.credentials_masked.mt5_server || "XMGlobal-MT5 2",
      sandbox: Boolean(acct.credentials_masked.sandbox),
    },
    is_autonomous_enabled: acct.is_autonomous_enabled,
    intensity_preset: acct.intensity_preset,
    allowed_styles: acct.allowed_styles.length ? acct.allowed_styles : ["INTRADAY"],
    market_scope: acct.market_scope,
    custom_symbols: acct.custom_symbols || [],
    focus_pairs_only: acct.focus_pairs_only,
    budget_mode: acct.budget_mode,
    budget_value: acct.budget_value,
    risk_mode: acct.risk_mode,
    risk_value: acct.risk_value,
    max_leverage: acct.max_leverage,
    position_limit_mode: acct.position_limit_mode,
    position_limit_count: acct.position_limit_count,
    global_safety_cap: acct.global_safety_cap,
    daily_loss_limit_pct: acct.daily_loss_limit_pct,
    block_same_direction_duplicate: acct.block_same_direction_duplicate,
    block_quarantined_pairs: acct.block_quarantined_pairs,
    news_shield_enabled: acct.news_shield_enabled,
    wallet_balance_usd: acct.wallet_balance_usd,
  };
}

export function AccountAutonomyConfigPanel({
  scope,
  compact = false,
  onChanged,
}: {
  scope: AccountScope;
  compact?: boolean;
  onChanged?: () => void;
}) {
  const [accounts, setAccounts] = useState<AccountProfile[]>([]);
  const [symbols, setSymbols] = useState<AccountSymbolOption[]>([]);
  const [selectedId, setSelectedId] = useState<string | "NEW">("NEW");
  const [draft, setDraft] = useState<AccountUpsertPayload>(() => emptyDraft(scope));
  const [panelOpen, setPanelOpen] = useState<boolean>(true);
  const [saving, setSaving] = useState(false);
  const [testing, setTesting] = useState(false);
  const [feedback, setFeedback] = useState<{ msg: string; tone: "ok" | "err" } | null>(null);
  const [liveTestStatus, setLiveTestStatus] = useState<{
    connected: boolean;
    message: string;
    balance_usd?: number;
  } | null>(null);

  const loadAccounts = useCallback(
    async (preferId?: string) => {
      try {
        const res = await accountsApi.list(scope);
        setAccounts(res.accounts);
        setSymbols(res.symbols || []);
        const pick =
          (preferId && res.accounts.find((a) => a.account_id === preferId)) ||
          res.accounts[0];
        if (pick) {
          setSelectedId(pick.account_id);
          setDraft(profileToDraft(pick));
          setLiveTestStatus({
            connected: pick.connection_status === "CONNECTED",
            message: pick.connection_message,
            balance_usd: pick.wallet_balance_usd,
          });
        } else {
          setSelectedId("NEW");
          setDraft(emptyDraft(scope));
        }
      } catch (err) {
        setFeedback({
          msg: err instanceof Error ? err.message : "Hesaplar yüklenemedi",
          tone: "err",
        });
      }
    },
    [scope]
  );

  useEffect(() => {
    void loadAccounts();
  }, [loadAccounts]);

  const activeAccount = useMemo(
    () => (selectedId !== "NEW" ? accounts.find((a) => a.account_id === selectedId) ?? null : null),
    [accounts, selectedId]
  );

  const selectAccount = (acct: AccountProfile) => {
    setSelectedId(acct.account_id);
    setDraft(profileToDraft(acct));
    setPanelOpen(true);
    setLiveTestStatus({
      connected: acct.connection_status === "CONNECTED",
      message: acct.connection_message,
      balance_usd: acct.wallet_balance_usd,
    });
    setFeedback(null);
  };

  const startNewAccount = () => {
    setSelectedId("NEW");
    setDraft(emptyDraft(scope));
    setPanelOpen(true);
    setLiveTestStatus(null);
    setFeedback(null);
  };

  const toggleStyle = (style: StyleId) => {
    setDraft((prev) => {
      const exists = prev.allowed_styles.includes(style);
      const next = exists
        ? prev.allowed_styles.filter((s) => s !== style)
        : [...prev.allowed_styles, style];
      return { ...prev, allowed_styles: next.length ? next : [style] };
    });
  };

  const toggleCustomSymbol = (sym: string) => {
    setDraft((prev) => {
      const exists = prev.custom_symbols.includes(sym);
      const next = exists
        ? prev.custom_symbols.filter((s) => s !== sym)
        : [...prev.custom_symbols, sym];
      return { ...prev, custom_symbols: next };
    });
  };

  const handleTestConnection = async () => {
    setTesting(true);
    setFeedback(null);
    try {
      const hasNewSecret =
        Boolean(draft.credentials.api_key?.trim()) ||
        Boolean(draft.credentials.mt5_password?.trim()) ||
        draft.exchange === "PAPER";

      if (selectedId !== "NEW" && !hasNewSecret) {
        const res = await accountsApi.testAccount(selectedId);
        setLiveTestStatus(res.test_result);
        setAccounts((prev) =>
          prev.map((a) => (a.account_id === selectedId ? res.account : a))
        );
        if (res.test_result.connected && res.test_result.balance_usd > 0) {
          setDraft((d) => ({ ...d, wallet_balance_usd: res.test_result.balance_usd }));
        }
      } else {
        const res = await accountsApi.testPreview(draft.exchange, {
          ...draft.credentials,
          wallet_balance_usd: draft.wallet_balance_usd,
        });
        setLiveTestStatus(res);
        if (res.connected && res.balance_usd > 0) {
          setDraft((d) => ({ ...d, wallet_balance_usd: res.balance_usd }));
        }
      }
    } catch (err) {
      setLiveTestStatus({
        connected: false,
        message: err instanceof Error ? err.message : "Bağlantı testi başarısız",
      });
    } finally {
      setTesting(false);
    }
  };

  const handleSave = async (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    setSaving(true);
    setFeedback(null);
    try {
      let saved: AccountProfile;
      if (selectedId === "NEW") {
        const res = await accountsApi.create(draft);
        saved = res.account;
      } else {
        const res = await accountsApi.update(selectedId, draft);
        saved = res.account;
      }
      await loadAccounts(saved.account_id);
      setFeedback({ msg: "Hesap ve otonom kurallar kaydedildi.", tone: "ok" });
      onChanged?.();
    } catch (err) {
      setFeedback({
        msg: err instanceof Error ? err.message : "Kayıt başarısız",
        tone: "err",
      });
    } finally {
      setSaving(false);
    }
  };

  const handleQuickToggleAutonomy = async (acct: AccountProfile) => {
    try {
      const res = await accountsApi.toggleAutonomy(acct.account_id, !acct.is_autonomous_enabled);
      setAccounts((prev) =>
        prev.map((a) => (a.account_id === acct.account_id ? res.account : a))
      );
      if (selectedId === acct.account_id) {
        setDraft((d) => ({ ...d, is_autonomous_enabled: res.account.is_autonomous_enabled }));
      }
      onChanged?.();
    } catch (err) {
      setFeedback({
        msg: err instanceof Error ? err.message : "Otonom anahtarı güncellenemedi",
        tone: "err",
      });
    }
  };

  const handleDelete = async () => {
    if (selectedId === "NEW") return;
    try {
      await accountsApi.remove(selectedId);
      setFeedback({ msg: "Hesap silindi.", tone: "ok" });
      await loadAccounts();
      onChanged?.();
    } catch (err) {
      setFeedback({
        msg: err instanceof Error ? err.message : "Silinemedi",
        tone: "err",
      });
    }
  };

  const plainTurkishSummary = useMemo(() => {
    const budgetText =
      draft.budget_mode === "BALANCE_PCT"
        ? `%${draft.budget_value} Bakiye Bütçe`
        : `$${Number(draft.budget_value || 0).toLocaleString("tr-TR")} Bütçe`;
    const presetMap: Record<IntensityPresetId, string> = {
      SNIPER: "Keskin Nişancı",
      BALANCED: "Dengeli",
      ACTIVE: "Aktif",
    };
    const styleNames: Record<StyleId, string> = {
      SCALP: "Scalp",
      INTRADAY: "Gün İçi",
      SWING: "Swing",
    };
    const marketNames: Record<MarketScopeId, string> = {
      ALL: "Tüm Piyasalar",
      CRYPTO: "Kripto",
      METALS: "Altın & Emtia",
      FOREX: "Forex",
      INDICES: "Endeksler",
      CUSTOM: `${draft.custom_symbols.length} Özel Parite`,
    };
    const limitText =
      draft.position_limit_mode === "GLOBAL"
        ? `Toplu (${draft.position_limit_count ? `Maks. ${draft.position_limit_count}` : "Sınırsız"})`
        : `Bireysel (${draft.position_limit_count ? `Parite Başı Maks. ${draft.position_limit_count}` : "Sınırsız"}${
            draft.global_safety_cap ? ` · Tavan ${draft.global_safety_cap}` : ""
          })`;
    const levText = draft.max_leverage == null ? "Oto-Güvenli" : `Maks. ${draft.max_leverage}x`;

    return `📋 Özet: ${budgetText} · ${presetMap[draft.intensity_preset]} · ${draft.allowed_styles
      .map((s) => styleNames[s])
      .join(" + ")} · ${marketNames[draft.market_scope]} · ${limitText} · ${levText}`;
  }, [draft]);

  return (
    <section
      data-testid="unified-account-hub"
      className="rounded-lg bg-panel border border-hairline overflow-hidden"
    >
      {/* Top Account Strip + Add New */}
      <div className="px-3 sm:px-4 py-2.5 border-b border-hairline flex flex-wrap items-center justify-between gap-2 bg-elevated/40">
        <div className="flex items-center gap-2 min-w-0">
          <Zap className="w-4 h-4 text-gold shrink-0" />
          <span className="text-xs sm:text-sm font-semibold text-ink truncate">
            Tek Panel Hesap &amp; Otonom Ayarlar
          </span>
          <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-canvas border border-hairline text-muted shrink-0">
            {accounts.length} Hesap
          </span>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            onClick={startNewAccount}
            className={`h-7 px-2.5 rounded border text-[11px] font-semibold inline-flex items-center gap-1 transition-colors ${
              selectedId === "NEW"
                ? "bg-gold/15 border-gold text-gold"
                : "bg-canvas border-hairline text-ink hover:border-gold/50"
            }`}
          >
            <Plus className="w-3.5 h-3.5" />
            <span>API Hesap Ekle</span>
          </button>
          <button
            type="button"
            onClick={() => setPanelOpen((p) => !p)}
            className="h-7 px-2 rounded bg-canvas border border-hairline text-muted hover:text-ink inline-flex items-center"
            title={panelOpen ? "Paneli Daralt" : "Paneli Genişlet"}
          >
            {panelOpen ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
          </button>
        </div>
      </div>

      {/* Connected Account Cards Carousel */}
      {accounts.length > 0 && (
        <div className="px-3 sm:px-4 py-2 border-b border-hairline flex flex-nowrap items-center gap-2 overflow-x-auto no-scrollbar bg-canvas/50">
          {accounts.map((acct) => {
            const active = selectedId === acct.account_id;
            const exLabel = EXCHANGES.find((e) => e.id === acct.exchange)?.label ?? acct.exchange;
            return (
              <div
                key={acct.account_id}
                onClick={() => selectAccount(acct)}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") selectAccount(acct);
                }}
                className={`px-2.5 py-1.5 rounded border cursor-pointer shrink-0 flex items-center gap-2.5 transition-colors ${
                  active
                    ? "bg-elevated border-gold text-ink"
                    : "bg-canvas border-hairline text-muted hover:text-ink"
                }`}
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5 text-[11px] font-semibold text-ink whitespace-nowrap">
                    <span className="font-mono text-[10px] px-1 py-0.2 rounded bg-panel border border-hairline text-gold">
                      {exLabel}
                    </span>
                    <span className="truncate max-w-[140px]">{acct.label}</span>
                  </div>
                  <div className="text-[10px] font-mono tabular-nums text-muted whitespace-nowrap">
                    Bütçe: ${acct.allocated_budget_usd.toLocaleString("en-US", { maximumFractionDigits: 0 })} ·{" "}
                    {acct.position_limit_mode === "GLOBAL"
                      ? `Toplu ${acct.position_limit_count ?? "∞"}`
                      : `Parite ${acct.position_limit_count ?? "∞"}`}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    void handleQuickToggleAutonomy(acct);
                  }}
                  className={`px-2 py-0.5 rounded-full text-[10px] font-mono font-bold border whitespace-nowrap ${
                    acct.is_autonomous_enabled
                      ? "bg-long/15 border-long/50 text-long"
                      : "bg-panel border-hairline text-muted hover:text-ink"
                  }`}
                >
                  {acct.is_autonomous_enabled ? "OTONOM AÇIK" : "KAPALI"}
                </button>
              </div>
            );
          })}
        </div>
      )}

      {panelOpen && (
        <form onSubmit={(e) => void handleSave(e)} className={compact ? "p-3 space-y-3" : "p-4 space-y-4"}>
          {/* BLOCK A — Hesap & Borsa API Bağlantısı */}
          <div className="p-3 rounded bg-canvas border border-hairline space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-xs font-semibold text-ink">
                1. Hesap &amp; Borsa API Bağlantısı
              </div>
              <button
                type="button"
                onClick={() =>
                  setDraft((d) => ({ ...d, is_autonomous_enabled: !d.is_autonomous_enabled }))
                }
                className={`h-7 px-2.5 rounded-full border text-[11px] font-mono font-bold transition-colors ${
                  draft.is_autonomous_enabled
                    ? "bg-long/20 border-long text-long"
                    : "bg-elevated border-hairline text-muted hover:text-ink"
                }`}
              >
                Otonom Al-Sat: {draft.is_autonomous_enabled ? "AÇIK" : "KAPALI"}
              </button>
            </div>

            {/* Exchange Selector Pills */}
            <div className="flex flex-wrap items-center gap-1.5">
              {EXCHANGES.map((ex) => {
                const active = draft.exchange === ex.id;
                return (
                  <button
                    key={ex.id}
                    type="button"
                    onClick={() => setDraft((d) => ({ ...d, exchange: ex.id }))}
                    className={`px-2.5 py-1 rounded border text-[11px] font-mono transition-colors ${
                      active
                        ? "bg-elevated border-gold text-gold font-bold"
                        : "bg-panel border-hairline text-muted hover:text-ink"
                    }`}
                  >
                    {ex.label}
                  </button>
                );
              })}
            </div>

            {/* Dynamic Minimal Credentials */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2 text-xs">
              <label className="space-y-1">
                <span className="text-[11px] text-muted">Hesap Etiketi</span>
                <input
                  value={draft.label}
                  onChange={(e) => setDraft((d) => ({ ...d, label: e.target.value }))}
                  placeholder="ör. Ana Binance Futures"
                  className="w-full h-8 px-2.5 rounded bg-panel border border-hairline text-ink font-sans"
                  required
                />
              </label>

              {draft.exchange === "XM_MT5" ? (
                <>
                  <label className="space-y-1">
                    <span className="text-[11px] text-muted">XM MT5 Login</span>
                    <input
                      value={draft.credentials.mt5_login || ""}
                      onChange={(e) =>
                        setDraft((d) => ({
                          ...d,
                          credentials: { ...d.credentials, mt5_login: e.target.value },
                        }))
                      }
                      placeholder="80412991"
                      className="w-full h-8 px-2.5 rounded bg-panel border border-hairline text-ink font-mono"
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="text-[11px] text-muted">XM Sunucu</span>
                    <input
                      value={draft.credentials.mt5_server || ""}
                      onChange={(e) =>
                        setDraft((d) => ({
                          ...d,
                          credentials: { ...d.credentials, mt5_server: e.target.value },
                        }))
                      }
                      placeholder="XMGlobal-MT5 2"
                      className="w-full h-8 px-2.5 rounded bg-panel border border-hairline text-ink font-mono"
                    />
                  </label>
                  <label className="space-y-1 sm:col-span-2 lg:col-span-3">
                    <span className="text-[11px] text-muted">XM Şifre</span>
                    <input
                      type="password"
                      value={draft.credentials.mt5_password || ""}
                      onChange={(e) =>
                        setDraft((d) => ({
                          ...d,
                          credentials: { ...d.credentials, mt5_password: e.target.value },
                        }))
                      }
                      placeholder={
                        activeAccount?.credentials_masked.has_mt5_password
                          ? "Kayıtlı şifreyi korumak için boş bırakın"
                          : "MT5 İşlem Şifresi"
                      }
                      className="w-full h-8 px-2.5 rounded bg-panel border border-hairline text-ink font-mono"
                    />
                  </label>
                </>
              ) : draft.exchange === "PAPER" ? (
                <label className="space-y-1 sm:col-span-1 lg:col-span-2">
                  <span className="text-[11px] text-muted">Sanal Cüzdan Bakiyesi ($)</span>
                  <input
                    type="number"
                    min={100}
                    step={100}
                    value={draft.wallet_balance_usd ?? 100000}
                    onChange={(e) =>
                      setDraft((d) => ({
                        ...d,
                        wallet_balance_usd: Math.max(100, Number(e.target.value) || 1000),
                      }))
                    }
                    className="w-full h-8 px-2.5 rounded bg-panel border border-hairline text-ink font-mono"
                  />
                </label>
              ) : (
                <>
                  <label className="space-y-1">
                    <span className="text-[11px] text-muted flex justify-between">
                      <span>API Key</span>
                      {activeAccount?.credentials_masked.has_api_key && (
                        <span className="font-mono text-[10px] text-long">
                          {activeAccount.credentials_masked.api_key_masked}
                        </span>
                      )}
                    </span>
                    <input
                      type="password"
                      value={draft.credentials.api_key || ""}
                      onChange={(e) =>
                        setDraft((d) => ({
                          ...d,
                          credentials: { ...d.credentials, api_key: e.target.value },
                        }))
                      }
                      placeholder={
                        activeAccount?.credentials_masked.has_api_key
                          ? "Mevcut anahtarı korumak için boş bırakın"
                          : "Borsa API Key"
                      }
                      className="w-full h-8 px-2.5 rounded bg-panel border border-hairline text-ink font-mono"
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="text-[11px] text-muted">API Secret</span>
                    <input
                      type="password"
                      value={draft.credentials.api_secret || ""}
                      onChange={(e) =>
                        setDraft((d) => ({
                          ...d,
                          credentials: { ...d.credentials, api_secret: e.target.value },
                        }))
                      }
                      placeholder={
                        activeAccount?.credentials_masked.has_api_secret
                          ? "Mevcut gizli anahtarı korumak için boş bırakın"
                          : "Borsa API Secret"
                      }
                      className="w-full h-8 px-2.5 rounded bg-panel border border-hairline text-ink font-mono"
                    />
                  </label>
                </>
              )}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
              <button
                type="button"
                onClick={() => void handleTestConnection()}
                disabled={testing}
                className="h-7 px-3 rounded bg-elevated hover:bg-hairline border border-hairline text-ink text-[11px] font-medium inline-flex items-center gap-1.5"
              >
                <RefreshCw className={`w-3 h-3 text-gold ${testing ? "animate-spin" : ""}`} />
                <span>{testing ? "Test Ediliyor..." : "Bağlantıyı Test Et"}</span>
              </button>

              {liveTestStatus && (
                <span
                  className={`text-[11px] font-mono flex items-center gap-1 ${
                    liveTestStatus.connected ? "text-long" : "text-gold"
                  }`}
                >
                  <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                  <span>{liveTestStatus.message}</span>
                </span>
              )}
            </div>
          </div>

          {/* BLOCK B — Strateji Modu, İşlem Stili & Piyasa Seçimi (Exact Fırsatlar Preset Aesthetic) */}
          <div className="p-3 rounded bg-canvas border border-hairline space-y-2.5">
            <div className="text-xs font-semibold text-ink">
              2. Strateji Modu, İşlem Stili &amp; Piyasa Seçimi
            </div>

            {/* 3 Minimalist Preset Cards */}
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-1.5">
              {PRESETS.map((p) => {
                const active = draft.intensity_preset === p.id;
                return (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => setDraft((d) => ({ ...d, intensity_preset: p.id }))}
                    className={`px-3 py-1.5 rounded border text-left transition-colors ${
                      active
                        ? "bg-elevated border-gold text-ink"
                        : "bg-panel border-hairline text-muted hover:text-ink"
                    }`}
                  >
                    <div className="text-xs font-mono font-bold leading-tight">{p.label}</div>
                    <div className="text-[10px] font-mono text-muted">{p.sub}</div>
                  </button>
                );
              })}
            </div>

            {/* Multi-select Trading Styles */}
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-[11px] text-muted mr-1">Stil:</span>
              {STYLE_PILLS.map((st) => {
                const active = draft.allowed_styles.includes(st.id);
                return (
                  <button
                    key={st.id}
                    type="button"
                    onClick={() => toggleStyle(st.id)}
                    className={`px-2.5 py-1 rounded border text-[11px] font-mono transition-colors ${
                      active
                        ? "bg-elevated border-gold text-gold font-semibold"
                        : "bg-panel border-hairline text-muted hover:text-ink"
                    }`}
                  >
                    {st.label}
                  </button>
                );
              })}
            </div>

            {/* Market Category Scope */}
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-[11px] text-muted mr-1">Piyasa:</span>
              {MARKET_PILLS.map((m) => {
                const active = draft.market_scope === m.id;
                return (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setDraft((d) => ({ ...d, market_scope: m.id }))}
                    className={`px-2.5 py-1 rounded border text-[11px] transition-colors ${
                      active
                        ? "bg-elevated border-gold text-ink font-semibold"
                        : "bg-panel border-hairline text-muted hover:text-ink"
                    }`}
                  >
                    {m.label}
                  </button>
                );
              })}
              <button
                type="button"
                onClick={() => setDraft((d) => ({ ...d, focus_pairs_only: !d.focus_pairs_only }))}
                className={`ml-auto px-2.5 py-1 rounded border text-[11px] font-medium transition-colors ${
                  draft.focus_pairs_only
                    ? "bg-gold/15 border-gold/50 text-gold"
                    : "bg-panel border-hairline text-muted"
                }`}
              >
                ⭐ Sadece Kanıtlı Odak Pariteler
              </button>
            </div>

            {/* Expandable Inline Custom Symbols Grid */}
            {draft.market_scope === "CUSTOM" && symbols.length > 0 && (
              <div className="pt-1 flex flex-wrap gap-1.5">
                {symbols.map((s) => {
                  const selected = draft.custom_symbols.includes(s.symbol);
                  return (
                    <button
                      key={s.symbol}
                      type="button"
                      onClick={() => toggleCustomSymbol(s.symbol)}
                      className={`px-2 py-0.5 rounded-full border text-[10px] font-mono transition-colors ${
                        selected
                          ? "bg-gold/15 border-gold text-gold font-bold"
                          : "bg-panel border-hairline text-muted hover:text-ink"
                      }`}
                    >
                      {s.symbol}
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          {/* BLOCK C — Otonom Bütçe, Risk & Kaldıraç Tahsisi */}
          <div className="p-3 rounded bg-canvas border border-hairline space-y-2.5">
            <div className="text-xs font-semibold text-ink">
              3. Otonom Bütçe, Risk &amp; Kaldıraç Tahsisi
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
              {/* Budget Ceiling */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[11px] text-muted">Ayrılan Otonom Bütçe Tavanı</span>
                  <div className="inline-flex rounded border border-hairline bg-panel p-0.5 text-[10px] font-mono">
                    <button
                      type="button"
                      onClick={() => setDraft((d) => ({ ...d, budget_mode: "FIXED_USD", budget_value: 1000 }))}
                      className={`px-2 py-0.5 rounded ${
                        draft.budget_mode === "FIXED_USD" ? "bg-elevated text-gold font-bold" : "text-muted"
                      }`}
                    >
                      Sabit Tutar ($)
                    </button>
                    <button
                      type="button"
                      onClick={() => setDraft((d) => ({ ...d, budget_mode: "BALANCE_PCT", budget_value: 25 }))}
                      className={`px-2 py-0.5 rounded ${
                        draft.budget_mode === "BALANCE_PCT" ? "bg-elevated text-gold font-bold" : "text-muted"
                      }`}
                    >
                      Bakiye %
                    </button>
                  </div>
                </div>
                <div className="flex flex-wrap items-center gap-1.5">
                  <input
                    type="number"
                    min={1}
                    max={draft.budget_mode === "BALANCE_PCT" ? 100 : undefined}
                    step={draft.budget_mode === "BALANCE_PCT" ? 5 : 100}
                    value={draft.budget_value}
                    onChange={(e) =>
                      setDraft((d) => ({
                        ...d,
                        budget_value: Math.max(1, Number(e.target.value) || 1),
                      }))
                    }
                    className="w-24 h-7 px-2 rounded bg-panel border border-hairline font-mono text-ink"
                  />
                  {(draft.budget_mode === "FIXED_USD" ? [500, 1000, 2500] : [25, 50, 100]).map((v) => (
                    <button
                      key={v}
                      type="button"
                      onClick={() => setDraft((d) => ({ ...d, budget_value: v }))}
                      className={`h-7 px-2 rounded border font-mono text-[11px] ${
                        draft.budget_value === v
                          ? "bg-elevated border-gold text-gold font-bold"
                          : "bg-panel border-hairline text-muted hover:text-ink"
                      }`}
                    >
                      {draft.budget_mode === "FIXED_USD" ? `$${v.toLocaleString("tr-TR")}` : `%${v}`}
                    </button>
                  ))}
                </div>
              </div>

              {/* Risk per trade & Leverage */}
              <div className="space-y-1.5">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="text-[11px] text-muted mr-1">İşlem Başı Risk:</span>
                  {[0.5, 1.0, 2.0].map((r) => (
                    <button
                      key={r}
                      type="button"
                      onClick={() => setDraft((d) => ({ ...d, risk_mode: "RISK_PCT", risk_value: r }))}
                      className={`h-7 px-2 rounded border font-mono text-[11px] ${
                        draft.risk_mode === "RISK_PCT" && draft.risk_value === r
                          ? "bg-elevated border-gold text-gold font-bold"
                          : "bg-panel border-hairline text-muted hover:text-ink"
                      }`}
                    >
                      %{r}
                    </button>
                  ))}
                  <button
                    type="button"
                    onClick={() =>
                      setDraft((d) => ({ ...d, risk_mode: "FIXED_MARGIN_USD", risk_value: 100 }))
                    }
                    className={`h-7 px-2 rounded border font-mono text-[11px] ${
                      draft.risk_mode === "FIXED_MARGIN_USD"
                        ? "bg-elevated border-gold text-gold font-bold"
                        : "bg-panel border-hairline text-muted hover:text-ink"
                    }`}
                  >
                    Sabit $
                  </button>
                  {draft.risk_mode === "FIXED_MARGIN_USD" && (
                    <input
                      type="number"
                      min={10}
                      step={25}
                      value={draft.risk_value}
                      onChange={(e) =>
                        setDraft((d) => ({
                          ...d,
                          risk_value: Math.max(10, Number(e.target.value) || 10),
                        }))
                      }
                      className="w-20 h-7 px-2 rounded bg-panel border border-hairline font-mono text-ink"
                    />
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="text-[11px] text-muted mr-1">Maks. Kaldıraç:</span>
                  {LEVERAGE_PILLS.map((lv) => (
                    <button
                      key={lv.label}
                      type="button"
                      onClick={() => setDraft((d) => ({ ...d, max_leverage: lv.value }))}
                      className={`h-7 px-2 rounded border font-mono text-[11px] ${
                        draft.max_leverage === lv.value
                          ? "bg-elevated border-gold text-gold font-bold"
                          : "bg-panel border-hairline text-muted hover:text-ink"
                      }`}
                    >
                      {lv.label}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          </div>

          {/* BLOCK D — Eşzamanlı İşlem Limiti (Toplu vs Bireysel) & Koruma Kalkanı */}
          <div className="p-3 rounded bg-canvas border border-hairline space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-ink">
                <Shield className="w-3.5 h-3.5 text-gold" />
                <span>4. Eşzamanlı İşlem Limiti &amp; Koruma Kalkanı</span>
              </div>

              <div className="inline-flex rounded border border-hairline bg-panel p-0.5 text-[10px] font-mono">
                {(
                  [
                    ["GLOBAL", "Toplu (Tüm Pariteler Toplam)"],
                    ["PER_PAIR", "Bireysel (Parite Başına)"],
                  ] as [PositionLimitMode, string][]
                ).map(([mode, lbl]) => (
                  <button
                    key={mode}
                    type="button"
                    onClick={() =>
                      setDraft((d) => ({
                        ...d,
                        position_limit_mode: mode,
                        position_limit_count: mode === "GLOBAL" ? 5 : 2,
                      }))
                    }
                    className={`px-2 py-0.5 rounded transition-colors ${
                      draft.position_limit_mode === mode
                        ? "bg-elevated text-gold font-bold"
                        : "text-muted hover:text-ink"
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            </div>

            {/* Limit Count Pills */}
            <div className="flex flex-wrap items-center gap-1.5 text-xs">
              {draft.position_limit_mode === "GLOBAL" ? (
                <>
                  <span className="text-[11px] text-muted">Toplam Limit:</span>
                  {[
                    { v: 3, lbl: "Maks. 3" },
                    { v: 5, lbl: "Maks. 5" },
                    { v: 10, lbl: "Maks. 10" },
                    { v: null, lbl: "Sınırsız" },
                  ].map((item) => (
                    <button
                      key={item.lbl}
                      type="button"
                      onClick={() => setDraft((d) => ({ ...d, position_limit_count: item.v }))}
                      className={`h-7 px-2.5 rounded border font-mono text-[11px] ${
                        draft.position_limit_count === item.v
                          ? "bg-elevated border-gold text-gold font-bold"
                          : "bg-panel border-hairline text-muted hover:text-ink"
                      }`}
                    >
                      {item.lbl}
                    </button>
                  ))}
                </>
              ) : (
                <>
                  <span className="text-[11px] text-muted">Parite Başına:</span>
                  {[1, 2, 3].map((v) => (
                    <button
                      key={v}
                      type="button"
                      onClick={() => setDraft((d) => ({ ...d, position_limit_count: v }))}
                      className={`h-7 px-2.5 rounded border font-mono text-[11px] ${
                        draft.position_limit_count === v
                          ? "bg-elevated border-gold text-gold font-bold"
                          : "bg-panel border-hairline text-muted hover:text-ink"
                      }`}
                    >
                      {v}
                    </button>
                  ))}
                  <span className="text-[11px] text-muted ml-2">Genel Güvenlik Tavanı:</span>
                  <input
                    type="number"
                    min={1}
                    placeholder="Sınırsız"
                    value={draft.global_safety_cap ?? ""}
                    onChange={(e) => {
                      const raw = e.target.value.trim();
                      setDraft((d) => ({
                        ...d,
                        global_safety_cap: raw ? Math.max(1, Math.floor(Number(raw))) : null,
                      }));
                    }}
                    className="w-24 h-7 px-2 rounded bg-panel border border-hairline font-mono text-ink placeholder:text-muted/60"
                  />
                </>
              )}
            </div>

            {/* Single-Row Protection Switches */}
            <div className="flex flex-wrap items-center gap-1.5 pt-1 text-[11px]">
              <div className="flex items-center gap-1 mr-2">
                <span className="text-muted">Günlük Zarar Kilidi:</span>
                {[
                  { v: 3, lbl: "%3" },
                  { v: 5, lbl: "%5" },
                  { v: 10, lbl: "%10" },
                  { v: null, lbl: "Kapalı" },
                ].map((dl) => (
                  <button
                    key={dl.lbl}
                    type="button"
                    onClick={() => setDraft((d) => ({ ...d, daily_loss_limit_pct: dl.v }))}
                    className={`px-2 py-0.5 rounded border font-mono ${
                      draft.daily_loss_limit_pct === dl.v
                        ? "bg-elevated border-gold text-gold font-bold"
                        : "bg-panel border-hairline text-muted"
                    }`}
                  >
                    {dl.lbl}
                  </button>
                ))}
              </div>

              {(
                [
                  ["block_same_direction_duplicate", "Aynı Yönde Çift Giriş Engeli"],
                  ["block_quarantined_pairs", "Karantina Paritelerini Engelle"],
                  ["news_shield_enabled", "Haber Kalkanı (15dk)"],
                ] as const
              ).map(([field, label]) => {
                const on = Boolean(draft[field]);
                return (
                  <button
                    key={field}
                    type="button"
                    onClick={() => setDraft((d) => ({ ...d, [field]: !on }))}
                    className={`px-2 py-0.5 rounded border font-mono transition-colors ${
                      on
                        ? "bg-long/15 border-long/40 text-long"
                        : "bg-panel border-hairline text-muted"
                    }`}
                  >
                    {label}: {on ? "AÇIK" : "KAPALI"}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Live Plain-Turkish Summary + Primary Gold Save CTA */}
          <div className="p-2.5 rounded bg-elevated/60 border border-gold/30 flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-mono text-ink leading-snug">{plainTurkishSummary}</span>

            <div className="flex items-center gap-2 ml-auto shrink-0">
              {selectedId !== "NEW" && accounts.length > 1 && (
                <button
                  type="button"
                  onClick={() => void handleDelete()}
                  className="h-8 px-2.5 rounded bg-short/15 hover:bg-short/25 border border-short/40 text-short text-xs inline-flex items-center gap-1"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  <span>Sil</span>
                </button>
              )}
              <button
                type="submit"
                disabled={saving}
                className="h-8 px-3.5 rounded bg-gold hover:bg-gold/90 text-canvas text-xs font-bold inline-flex items-center gap-1.5 transition-colors disabled:opacity-50"
              >
                <Save className="w-3.5 h-3.5" />
                <span>{saving ? "Kaydediliyor..." : "Hesabı & Otonom Kuralları Kaydet"}</span>
              </button>
            </div>
          </div>

          {feedback && (
            <div
              className={`px-3 py-1.5 rounded border text-xs font-mono ${
                feedback.tone === "ok"
                  ? "bg-long/10 border-long/40 text-long"
                  : "bg-short/10 border-short/40 text-short"
              }`}
            >
              {feedback.msg}
            </div>
          )}
        </form>
      )}
    </section>
  );
}
