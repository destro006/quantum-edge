"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import {
  CheckCircle2,
  ChevronDown,
  Plus,
  RefreshCw,
  Save,
  Shield,
  SlidersHorizontal,
  Trash2,
  Wallet,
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
  type LiveOrderGuardStatus,
  type MarketScopeId,
  type PositionLimitMode,
  type StyleId,
} from "@/lib/accountsApi";
import { normalizeDecimalDraft, parseLocaleNumber } from "@/lib/num";

const LIVE_EXCHANGES: { id: ExchangeId; label: string }[] = [
  { id: "XM_MT5", label: "XM MT5" },
  { id: "BINANCE_FUTURES", label: "Binance Futures" },
  { id: "BYBIT", label: "Bybit" },
  { id: "OKX", label: "OKX" },
];

const TEST_EXCHANGES: { id: ExchangeId; label: string }[] = [
  { id: "PAPER", label: "Test (Paper)" },
  ...LIVE_EXCHANGES,
];

const PRESETS: { id: IntensityPresetId; label: string; badgeTr: string; sub: string }[] = [
  { id: "SNIPER", label: "KESKİN NİŞANCI", badgeTr: "Keskin Nişancı (≥88 · 1:3.0)", sub: "Nadir · ≥88 · 1:3.0 · 30dk" },
  { id: "BALANCED", label: "DENGELİ", badgeTr: "Dengeli (≥78 · 1:2.2)", sub: "Önerilen · ≥78 · 1:2.2 · 15dk" },
  { id: "ACTIVE", label: "AKTİF", badgeTr: "Aktif (≥68 · 1:1.6)", sub: "Sık · ≥68 · 1:1.6 · 5dk" },
];

const STYLE_PILLS: { id: StyleId; short: string; label: string }[] = [
  { id: "SCALP", short: "Scalp", label: "Scalp (1D–5D)" },
  { id: "INTRADAY", short: "Gün İçi", label: "Gün İçi (15D–1S)" },
  { id: "SWING", short: "Swing", label: "Swing (4S–1G)" },
];

const MARKET_PILLS: { id: MarketScopeId; label: string }[] = [
  { id: "ALL", label: "Tüm Piyasalar" },
  { id: "CRYPTO", label: "Kripto" },
  { id: "METALS", label: "Altın / Emtia" },
  { id: "FOREX", label: "Forex" },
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

const PAIR_CATEGORY_ORDER: { key: string; title: string; match: (assetClass: string) => boolean }[] = [
  { key: "CRYPTO", title: "Kripto", match: (c) => c === "CRYPTO" },
  { key: "METAL", title: "Emtia", match: (c) => c === "COMMODITY" || c === "METALS" || c === "METAL" },
  { key: "FOREX", title: "Forex", match: (c) => c === "FOREX" },
  { key: "INDEX", title: "Endeks", match: (c) => c === "INDEX" || c === "INDICES" },
];

type GroupKey = 1 | 2 | 3 | 4 | 5;
type AccordionMap = Record<GroupKey, boolean>;

const DEFAULT_ACCORDIONS: AccordionMap = { 1: true, 2: false, 3: false, 4: false, 5: false };

function CompactSwitch({
  checked,
  onChange,
  ariaLabel,
  testId,
}: {
  checked: boolean;
  onChange: () => void;
  ariaLabel: string;
  testId?: string;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={ariaLabel}
      data-testid={testId}
      onClick={(e) => {
        e.stopPropagation();
        onChange();
      }}
      className={`relative inline-flex h-5 w-9 shrink-0 cursor-pointer items-center rounded-full border transition-colors ${
        checked ? "bg-long/80 border-long" : "bg-[#151C26] border-[#2A3446]"
      }`}
    >
      <span
        className={`pointer-events-none inline-block h-3.5 w-3.5 transform rounded-full bg-white shadow transition-transform ${
          checked ? "translate-x-4" : "translate-x-0.5"
        }`}
      />
    </button>
  );
}

function AccordionCard({
  groupId,
  aiTarget,
  title,
  mobileSubtitle,
  summaryBadge,
  rightExtra,
  open,
  onToggle,
  children,
}: {
  groupId: GroupKey;
  aiTarget?: string;
  title: string;
  mobileSubtitle?: string;
  summaryBadge: React.ReactNode;
  rightExtra?: React.ReactNode;
  open: boolean;
  onToggle: () => void;
  children: React.ReactNode;
}) {
  return (
    <div
      data-testid={`accordion-group-${groupId}`}
      data-ai-target={aiTarget}
      className="rounded-xl bg-[#0F141C] border border-[#1E2636] overflow-hidden transition-colors"
    >
      <div
        role="button"
        tabIndex={0}
        aria-expanded={open}
        data-testid={`accordion-toggle-${groupId}`}
        onClick={onToggle}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            onToggle();
          }
        }}
        className="w-full px-3.5 py-2.5 flex items-center justify-between gap-2 cursor-pointer select-none hover:bg-[#141B26] transition-colors"
      >
        <div className="flex items-start gap-2 min-w-0">
          <ChevronDown
            className={`w-4 h-4 mt-0.5 text-muted shrink-0 transition-transform duration-200 ${
              open ? "rotate-180 text-gold" : ""
            }`}
          />
          <div className="min-w-0">
            <span className="text-xs font-semibold text-ink block truncate">{title}</span>
            {!open && mobileSubtitle && (
              <span
                data-testid={`accordion-mobile-summary-${groupId}`}
                className="sm:hidden text-[10px] font-mono text-gold/90 block truncate mt-0.5"
              >
                {mobileSubtitle}
              </span>
            )}
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {summaryBadge}
          {rightExtra}
        </div>
      </div>

      {open && (
        <div
          data-testid={`accordion-body-${groupId}`}
          className="px-3.5 pb-3.5 pt-2.5 border-t border-[#1A2230] space-y-3"
        >
          {children}
        </div>
      )}
    </div>
  );
}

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
    budget_value: 100,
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
    wallet_balance_usd: 100,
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
  const storageKey = `qe_account_accordions_${scope}_v1`;
  const exchangeChoices = scope === "TEST" ? TEST_EXCHANGES : LIVE_EXCHANGES;
  const [accounts, setAccounts] = useState<AccountProfile[]>([]);
  const [symbols, setSymbols] = useState<AccountSymbolOption[]>([]);
  const [liveOrderGuard, setLiveOrderGuard] = useState<LiveOrderGuardStatus | null>(null);
  const [selectedId, setSelectedId] = useState<string | "NEW">("NEW");
  const [draft, setDraft] = useState<AccountUpsertPayload>(() => emptyDraft(scope));
  const [walletBalText, setWalletBalText] = useState<string>("100");
  const [walletBalFocused, setWalletBalFocused] = useState<boolean>(false);
  const [budgetValText, setBudgetValText] = useState<string>("100");
  const [budgetValFocused, setBudgetValFocused] = useState<boolean>(false);
  const [fixedMarginText, setFixedMarginText] = useState<string>("10");
  const [fixedMarginFocused, setFixedMarginFocused] = useState<boolean>(false);

  useEffect(() => {
    if (!walletBalFocused) {
      setWalletBalText(String(draft.wallet_balance_usd ?? 100));
    }
  }, [draft.wallet_balance_usd, walletBalFocused]);

  useEffect(() => {
    if (!budgetValFocused) {
      setBudgetValText(String(draft.budget_value ?? 100));
    }
  }, [draft.budget_value, budgetValFocused]);

  useEffect(() => {
    if (!fixedMarginFocused && draft.risk_mode === "FIXED_MARGIN_USD") {
      setFixedMarginText(String(draft.risk_value ?? 10));
    }
  }, [draft.risk_mode, draft.risk_value, fixedMarginFocused]);
  const [accordions, setAccordions] = useState<AccordionMap>(() => {
    if (typeof window !== "undefined") {
      try {
        const raw = window.localStorage.getItem(storageKey);
        if (raw) {
          const parsed = JSON.parse(raw);
          return {
            1: parsed[1] ?? true,
            2: parsed[2] ?? false,
            3: parsed[3] ?? false,
            4: parsed[4] ?? false,
            5: parsed[5] ?? false,
          };
        }
      } catch {
        // fallback cleanly
      }
    }
    return DEFAULT_ACCORDIONS;
  });
  const [saving, setSaving] = useState(false);
  const [testing, setTesting] = useState(false);

  useEffect(() => {
    const onOpenGroup = (ev: Event) => {
      const grp = (ev as CustomEvent<{ group?: GroupKey }>).detail?.group;
      if (grp && grp >= 1 && grp <= 5) {
        setAccordions((prev) => ({ ...prev, [grp]: true }));
      }
    };
    window.addEventListener("qe:open-accordion-group", onOpenGroup);
    return () => window.removeEventListener("qe:open-accordion-group", onOpenGroup);
  }, []);
  const [feedback, setFeedback] = useState<{ msg: string; tone: "ok" | "err" } | null>(null);
  const [liveTestStatus, setLiveTestStatus] = useState<{
    connected: boolean;
    message: string;
    balance_usd?: number;
  } | null>(null);

  useEffect(() => {
    if (typeof window !== "undefined") {
      try {
        window.localStorage.setItem(storageKey, JSON.stringify(accordions));
      } catch {
        // ignore storage quota errors
      }
    }
  }, [accordions, storageKey]);

  const toggleGroup = (k: GroupKey) => {
    setAccordions((prev) => ({ ...prev, [k]: !prev[k] }));
  };

  const allExpanded = useMemo(
    () => accordions[1] && accordions[2] && accordions[3] && accordions[4] && accordions[5],
    [accordions]
  );

  const toggleAllGroups = () => {
    const nextVal = !allExpanded;
    setAccordions({ 1: nextVal, 2: nextVal, 3: nextVal, 4: nextVal, 5: nextVal });
  };

  const loadAccounts = useCallback(
    async (preferId?: string) => {
      try {
        const res = await accountsApi.list(scope);
        setAccounts(res.accounts);
        setSymbols(res.symbols || []);
        setLiveOrderGuard(res.live_order_guard ?? null);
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
    setAccordions((prev) => ({ ...prev, 1: true }));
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

  // Group symbols cleanly by category for CUSTOM selector
  const categorizedSymbols = useMemo(() => {
    return PAIR_CATEGORY_ORDER.map((cat) => ({
      ...cat,
      items: symbols.filter((s) => cat.match(String(s.asset_class || "").toUpperCase())),
    })).filter((g) => g.items.length > 0);
  }, [symbols]);

  // Live summary badges for each of the 5 accordion headers
  const badge1Text = useMemo(() => {
    const bal = liveTestStatus?.balance_usd ?? draft.wallet_balance_usd ?? 0;
    const isConn = liveTestStatus?.connected ?? activeAccount?.connection_status === "CONNECTED";
    return `${isConn ? "Bağlı" : "Hazır"} · $${Number(bal).toLocaleString("en-US", { maximumFractionDigits: 0 })}`;
  }, [liveTestStatus, draft.wallet_balance_usd, activeAccount]);

  const badge1 = useMemo(() => {
    const isConn = liveTestStatus?.connected ?? activeAccount?.connection_status === "CONNECTED";
    return (
      <span className="hidden sm:inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full bg-[#0B0F17] border border-[#1E2636] text-[10px] font-mono text-ink whitespace-nowrap">
        <span className={`w-1.5 h-1.5 rounded-full ${isConn ? "bg-long" : "bg-gold"}`} />
        <span>{badge1Text}</span>
      </span>
    );
  }, [liveTestStatus, activeAccount, badge1Text]);

  const badge2Text = useMemo(() => {
    const pBadge = PRESETS.find((p) => p.id === draft.intensity_preset)?.badgeTr ?? "Dengeli";
    const stylesTxt = draft.allowed_styles
      .map((s) => STYLE_PILLS.find((st) => st.id === s)?.short ?? s)
      .join(" + ");
    return `${pBadge} · ${stylesTxt}`;
  }, [draft.intensity_preset, draft.allowed_styles]);

  const badge3Text = useMemo(() => {
    const mName =
      draft.market_scope === "CUSTOM"
        ? `Özel Seçim (${draft.custom_symbols.length} Parite)`
        : MARKET_PILLS.find((m) => m.id === draft.market_scope)?.label ?? "Tüm Piyasalar";
    return `${mName} · ${draft.focus_pairs_only ? "Odak Açık" : "Tüm Pariteler"}`;
  }, [draft.market_scope, draft.custom_symbols.length, draft.focus_pairs_only]);

  const badge4Text = useMemo(() => {
    const bTxt =
      draft.budget_mode === "BALANCE_PCT"
        ? `%${draft.budget_value} Bütçe`
        : `$${Number(draft.budget_value || 0).toLocaleString("en-US")} Bütçe`;
    const rTxt =
      draft.risk_mode === "FIXED_MARGIN_USD" ? `$${draft.risk_value} Risk` : `%${draft.risk_value} Risk`;
    const lTxt = draft.max_leverage == null ? "Oto-Güvenli" : `Maks. ${draft.max_leverage}x`;
    return `${bTxt} · ${rTxt} · ${lTxt}`;
  }, [draft.budget_mode, draft.budget_value, draft.risk_mode, draft.risk_value, draft.max_leverage]);

  const badge5Text = useMemo(() => {
    const lim =
      draft.position_limit_mode === "GLOBAL"
        ? `Toplu (${draft.position_limit_count ? `Maks. ${draft.position_limit_count}` : "Sınırsız"})`
        : `Bireysel (${draft.position_limit_count ? `Parite ${draft.position_limit_count}` : "Sınırsız"})`;
    const dl = draft.daily_loss_limit_pct == null ? "Zarar Kilidi Yok" : `%${draft.daily_loss_limit_pct} Zarar Kilidi`;
    const shieldCnt = [
      draft.block_same_direction_duplicate,
      draft.block_quarantined_pairs,
      draft.news_shield_enabled,
    ].filter(Boolean).length;
    return `${lim} · ${dl} · ${shieldCnt} Kalkan`;
  }, [
    draft.position_limit_mode,
    draft.position_limit_count,
    draft.daily_loss_limit_pct,
    draft.block_same_direction_duplicate,
    draft.block_quarantined_pairs,
    draft.news_shield_enabled,
  ]);

  const compactSummary = useMemo(() => {
    const ex = exchangeChoices.find((e) => e.id === draft.exchange)?.label ?? draft.exchange;
    const bTxt =
      draft.budget_mode === "BALANCE_PCT"
        ? `%${draft.budget_value}`
        : `$${Number(draft.budget_value || 0).toLocaleString("en-US")}`;
    const lim =
      draft.position_limit_mode === "GLOBAL"
        ? `Toplu ${draft.position_limit_count ?? "∞"}`
        : `Parite ${draft.position_limit_count ?? "∞"}`;
    return `${ex} · ${bTxt} Bütçe · ${lim} · ${draft.is_autonomous_enabled ? "Otonom AÇIK" : "Manuel"}`;
  }, [draft]);

  return (
    <section
      data-testid="unified-account-hub"
      className="rounded-xl bg-panel border border-[#1E2636] overflow-hidden flex flex-col"
    >
      {/* Top Strip: Title + Add Account + Expand/Collapse All */}
      <div className="px-3.5 py-2.5 border-b border-[#1E2636] flex flex-wrap items-center justify-between gap-2 bg-[#0B0F17]">
        <div className="flex items-center gap-2 min-w-0">
          <Zap className="w-4 h-4 text-gold shrink-0" />
          <span className="text-xs sm:text-sm font-semibold text-ink truncate">
            Hesap &amp; Otonom Kurallar
          </span>
          <span className="text-[10px] font-mono px-1.5 py-0.5 rounded-full bg-panel border border-[#1E2636] text-muted shrink-0">
            {accounts.length} Hesap
          </span>
          <span
            data-testid="live-order-guard-badge"
            className={`hidden md:inline-flex items-center gap-1 px-2 py-0.5 rounded-full border text-[10px] font-medium whitespace-nowrap ${
              liveOrderGuard?.live_orders_enabled
                ? "bg-short/10 border-short/40 text-short"
                : "bg-emerald-500/10 border-emerald-500/35 text-emerald-300"
            }`}
          >
            <Shield className="w-3 h-3 shrink-0" />
            <span>
              {liveOrderGuard?.badge_tr ?? "Simülasyon Koruması Aktif — Gerçek Emir Kilidi Kapalı"}
            </span>
          </span>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={toggleAllGroups}
            className="text-[11px] text-muted hover:text-gold transition-colors whitespace-nowrap"
          >
            {allExpanded ? "Tüm Grupları Kapat" : "Tüm Grupları Aç"}
          </button>
          <button
            type="button"
            onClick={startNewAccount}
            className={`h-7 px-2.5 rounded-lg border text-[11px] font-semibold inline-flex items-center gap-1 whitespace-nowrap transition-colors ${
              selectedId === "NEW"
                ? "bg-gold/15 border-gold text-gold"
                : "bg-panel border-[#1E2636] text-ink hover:border-gold/50"
            }`}
          >
            <Plus className="w-3.5 h-3.5" />
            <span>Yeni Hesap</span>
          </button>
        </div>
      </div>

      {/* Compact Account Selector Strip */}
      {accounts.length > 0 && (
        <div className="px-3.5 py-2 border-b border-[#1E2636] flex flex-nowrap items-center gap-2 overflow-x-auto no-scrollbar bg-[#090D14]">
          {accounts.map((acct) => {
            const active = selectedId === acct.account_id;
            const exLabel = exchangeChoices.find((e) => e.id === acct.exchange)?.label ?? acct.exchange;
            return (
              <div
                key={acct.account_id}
                onClick={() => selectAccount(acct)}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") selectAccount(acct);
                }}
                className={`px-2.5 py-1.5 rounded-lg border cursor-pointer shrink-0 flex items-center gap-2.5 transition-colors ${
                  active
                    ? "bg-[#151C26] border-gold text-ink"
                    : "bg-[#0F141C] border-[#1E2636] text-muted hover:text-ink"
                }`}
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5 text-[11px] font-semibold text-ink whitespace-nowrap">
                    <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-[#0B0F17] border border-[#1E2636] text-gold">
                      {exLabel}
                    </span>
                    <span className="truncate max-w-[130px]">{acct.label}</span>
                  </div>
                  <div className="text-[10px] font-mono tabular-nums text-muted whitespace-nowrap mt-0.5">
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
                      : "bg-[#0B0F17] border-[#1E2636] text-muted hover:text-ink"
                  }`}
                >
                  {acct.is_autonomous_enabled ? "OTONOM AÇIK" : "KAPALI"}
                </button>
              </div>
            );
          })}
        </div>
      )}

      {/* 5 Independent Collapsible Accordion Cards */}
      <form onSubmit={(e) => void handleSave(e)} className="flex flex-col flex-1">
        <div className={compact ? "p-3 space-y-2.5" : "p-4 space-y-3"}>
          {/* GROUP 1: Borsa & API Bağlantısı */}
          <AccordionCard
            groupId={1}
            aiTarget="api-credentials-group-1"
            title="1. Borsa & API Bağlantısı"
            mobileSubtitle={badge1Text}
            summaryBadge={badge1}
            open={accordions[1]}
            onToggle={() => toggleGroup(1)}
            rightExtra={
              <div className="inline-flex items-center gap-1.5 pl-1">
                <span className="text-[10px] font-mono text-muted hidden sm:inline whitespace-nowrap">
                  Otonom:
                </span>
                <span
                  className={`text-[10px] font-mono font-bold whitespace-nowrap ${
                    draft.is_autonomous_enabled ? "text-long" : "text-muted"
                  }`}
                >
                  {draft.is_autonomous_enabled ? "AÇIK" : "KAPALI"}
                </span>
                <CompactSwitch
                  checked={draft.is_autonomous_enabled}
                  ariaLabel="Otonom Al-Sat"
                  onChange={() =>
                    setDraft((d) => ({ ...d, is_autonomous_enabled: !d.is_autonomous_enabled }))
                  }
                />
              </div>
            }
          >
            {/* Exchange Segmented Pills */}
            <div className="flex flex-wrap items-center gap-1.5">
              {exchangeChoices.map((ex) => {
                const active = draft.exchange === ex.id;
                return (
                  <button
                    key={ex.id}
                    type="button"
                    onClick={() => setDraft((d) => ({ ...d, exchange: ex.id }))}
                    className={`h-8 px-3 rounded-lg border text-[11px] font-mono whitespace-nowrap transition-colors ${
                      active
                        ? "bg-[#151C26] border-gold text-gold font-bold"
                        : "bg-[#0B0F17] border-[#1E2636] text-muted hover:text-ink"
                    }`}
                  >
                    {ex.label}
                  </button>
                );
              })}
            </div>

            {/* Symmetrical 2-Column Equal-Height Inputs */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs">
              <label className="space-y-1">
                <span className="text-[11px] text-muted block">Hesap Etiketi</span>
                <input
                  value={draft.label}
                  onChange={(e) => setDraft((d) => ({ ...d, label: e.target.value }))}
                  placeholder="ör. Ana Binance Futures"
                  className="w-full h-9 px-2.5 rounded-lg bg-[#0B0F17] border border-[#1E2636] text-ink font-sans focus:border-gold/60 outline-none"
                  required
                />
              </label>

              {draft.exchange === "XM_MT5" ? (
                <>
                  <label className="space-y-1">
                    <span className="text-[11px] text-muted block">XM MT5 Login</span>
                    <input
                      value={draft.credentials.mt5_login || ""}
                      onChange={(e) =>
                        setDraft((d) => ({
                          ...d,
                          credentials: { ...d.credentials, mt5_login: e.target.value },
                        }))
                      }
                      placeholder="80412991"
                      className="w-full h-9 px-2.5 rounded-lg bg-[#0B0F17] border border-[#1E2636] text-ink font-mono focus:border-gold/60 outline-none"
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="text-[11px] text-muted block">XM Sunucu</span>
                    <input
                      value={draft.credentials.mt5_server || ""}
                      onChange={(e) =>
                        setDraft((d) => ({
                          ...d,
                          credentials: { ...d.credentials, mt5_server: e.target.value },
                        }))
                      }
                      placeholder="XMGlobal-MT5 2"
                      className="w-full h-9 px-2.5 rounded-lg bg-[#0B0F17] border border-[#1E2636] text-ink font-mono focus:border-gold/60 outline-none"
                    />
                  </label>
                  <label className="space-y-1">
                    <span className="text-[11px] text-muted block">XM Şifre</span>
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
                      className="w-full h-9 px-2.5 rounded-lg bg-[#0B0F17] border border-[#1E2636] text-ink font-mono focus:border-gold/60 outline-none"
                    />
                  </label>
                </>
              ) : draft.exchange === "PAPER" ? (
                <div className="space-y-1.5">
                  <span className="text-[11px] text-muted block">Sanal Cüzdan Bakiyesi ($1+)</span>
                  <div className="flex flex-wrap items-center gap-1.5">
                    <input
                      type="text"
                      inputMode="decimal"
                      value={walletBalText}
                      onFocus={() => setWalletBalFocused(true)}
                      onChange={(e) => {
                        const txt = e.target.value.replace(",", ".");
                        setWalletBalText(txt);
                        const p = Number(txt);
                        if (txt.trim() !== "" && Number.isFinite(p) && p >= 1) {
                          setDraft((d) => ({ ...d, wallet_balance_usd: p }));
                        }
                      }}
                      onBlur={() => {
                        setWalletBalFocused(false);
                        const p = Number(walletBalText);
                        const clean =
                          Number.isFinite(p) && walletBalText.trim() !== ""
                            ? Math.max(1, Number(p.toFixed(2)))
                            : 1;
                        setWalletBalText(String(clean));
                        setDraft((d) => ({ ...d, wallet_balance_usd: clean }));
                      }}
                      className="w-28 h-9 px-2.5 rounded-lg bg-[#0B0F17] border border-[#1E2636] text-ink font-mono focus:border-gold/60 outline-none"
                    />
                    {[10, 25, 50, 100].map((v) => (
                      <button
                        key={v}
                        type="button"
                        onClick={() => {
                          setWalletBalText(String(v));
                          setDraft((d) => ({ ...d, wallet_balance_usd: v }));
                        }}
                        className={`h-8 px-2.5 rounded-lg border font-mono text-[11px] transition-colors ${
                          draft.wallet_balance_usd === v
                            ? "bg-[#151C26] border-gold text-gold font-bold"
                            : "bg-panel border-[#1E2636] text-muted hover:text-ink"
                        }`}
                      >
                        ${v}
                      </button>
                    ))}
                  </div>
                </div>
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
                          ? "Mevcut anahtar korunur"
                          : "Borsa API Key"
                      }
                      className="w-full h-9 px-2.5 rounded-lg bg-[#0B0F17] border border-[#1E2636] text-ink font-mono focus:border-gold/60 outline-none"
                    />
                  </label>
                  <label className="space-y-1 sm:col-span-2">
                    <span className="text-[11px] text-muted block">API Secret</span>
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
                          ? "Mevcut gizli anahtar korunur"
                          : "Borsa API Secret"
                      }
                      className="w-full h-9 px-2.5 rounded-lg bg-[#0B0F17] border border-[#1E2636] text-ink font-mono focus:border-gold/60 outline-none"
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
                className="h-8 px-3 rounded-lg bg-[#151C26] hover:bg-[#1C2634] border border-[#253044] text-ink text-[11px] font-medium inline-flex items-center gap-1.5 whitespace-nowrap"
              >
                <RefreshCw className={`w-3.5 h-3.5 text-gold ${testing ? "animate-spin" : ""}`} />
                <span>{testing ? "Test Ediliyor..." : "Bağlantıyı Test Et"}</span>
              </button>

              {liveTestStatus && (
                <span
                  className={`text-[11px] font-mono inline-flex items-center gap-1 ${
                    liveTestStatus.connected ? "text-long" : "text-gold"
                  }`}
                >
                  <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                  <span>{liveTestStatus.message}</span>
                </span>
              )}
            </div>
          </AccordionCard>

          {/* GROUP 2: Strateji Yoğunluğu & İşlem Stili */}
          <AccordionCard
            groupId={2}
            aiTarget="autonomy-preset-group-2"
            title="2. Strateji Yoğunluğu & İşlem Stili"
            mobileSubtitle={badge2Text}
            open={accordions[2]}
            onToggle={() => toggleGroup(2)}
            summaryBadge={
              <span className="hidden sm:inline-block px-2 py-0.5 rounded-full bg-[#0B0F17] border border-[#1E2636] text-[10px] font-mono text-gold whitespace-nowrap">
                {badge2Text}
              </span>
            }
          >
            {/* Equal-Height 3-Column Preset Cards */}
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
              {PRESETS.map((p) => {
                const active = draft.intensity_preset === p.id;
                return (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => setDraft((d) => ({ ...d, intensity_preset: p.id }))}
                    className={`min-h-[58px] px-3 py-2 rounded-lg border text-left flex flex-col justify-center transition-colors ${
                      active
                        ? "bg-[#151C26] border-gold text-ink"
                        : "bg-[#0B0F17] border-[#1E2636] text-muted hover:text-ink"
                    }`}
                  >
                    <div className="text-xs font-mono font-bold leading-tight whitespace-nowrap">{p.label}</div>
                    <div className="text-[10px] font-mono text-muted mt-0.5 whitespace-nowrap">{p.sub}</div>
                  </button>
                );
              })}
            </div>

            {/* Single-Row Aligned Style Pills */}
            <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
              <span className="text-[11px] text-muted mr-1 whitespace-nowrap">İşlem Stili:</span>
              {STYLE_PILLS.map((st) => {
                const active = draft.allowed_styles.includes(st.id);
                return (
                  <button
                    key={st.id}
                    type="button"
                    onClick={() => toggleStyle(st.id)}
                    className={`h-8 px-3 rounded-lg border text-[11px] font-mono whitespace-nowrap transition-colors ${
                      active
                        ? "bg-[#151C26] border-gold text-gold font-semibold"
                        : "bg-[#0B0F17] border-[#1E2636] text-muted hover:text-ink"
                    }`}
                  >
                    {st.label}
                  </button>
                );
              })}
            </div>
          </AccordionCard>

          {/* GROUP 3: Piyasa & Parite Kapsamı */}
          <AccordionCard
            groupId={3}
            title="3. Piyasa & Parite Kapsamı"
            mobileSubtitle={badge3Text}
            open={accordions[3]}
            onToggle={() => toggleGroup(3)}
            summaryBadge={
              <span className="hidden sm:inline-block px-2 py-0.5 rounded-full bg-[#0B0F17] border border-[#1E2636] text-[10px] font-mono text-ink whitespace-nowrap">
                {badge3Text}
              </span>
            }
          >
            <div className="flex flex-wrap items-center gap-1.5">
              {MARKET_PILLS.map((m) => {
                const active = draft.market_scope === m.id;
                return (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setDraft((d) => ({ ...d, market_scope: m.id }))}
                    className={`h-8 px-3 rounded-lg border text-[11px] whitespace-nowrap transition-colors ${
                      active
                        ? "bg-[#151C26] border-gold text-gold font-semibold"
                        : "bg-[#0B0F17] border-[#1E2636] text-muted hover:text-ink"
                    }`}
                  >
                    {m.label}
                  </button>
                );
              })}
            </div>

            {/* Clean Focus Filter Toggle Row */}
            <div
              data-ai-target="focus-filter-row"
              className="rounded-lg bg-[#0B0F17] border border-[#1E2636] px-3 py-2 flex items-center justify-between gap-3"
            >
              <div className="min-w-0">
                <div className="text-xs font-medium text-ink">⭐ Sadece Kanıtlı Odak Pariteler</div>
                <div className="text-[10px] text-muted truncate">
                  Walk-Forward onaylı kârlı pariteler dışındakileri otonomda pas geçer.
                </div>
              </div>
              <CompactSwitch
                checked={draft.focus_pairs_only}
                ariaLabel="Sadece Kanıtlı Odak Pariteler"
                onChange={() => setDraft((d) => ({ ...d, focus_pairs_only: !d.focus_pairs_only }))}
              />
            </div>

            {/* Sub-Collapsible Category-Grouped Pair Grid (ONLY when CUSTOM) */}
            {draft.market_scope === "CUSTOM" && categorizedSymbols.length > 0 && (
              <div className="space-y-2.5 pt-1">
                {categorizedSymbols.map((cat) => (
                  <div key={cat.key} className="space-y-1">
                    <div className="text-[10px] font-mono uppercase tracking-wider text-muted">
                      {cat.title}
                    </div>
                    <div className="grid grid-cols-3 sm:grid-cols-4 gap-1.5">
                      {cat.items.map((s) => {
                        const selected = draft.custom_symbols.includes(s.symbol);
                        return (
                          <button
                            key={s.symbol}
                            type="button"
                            onClick={() => toggleCustomSymbol(s.symbol)}
                            className={`h-8 px-2 rounded-lg border text-[11px] font-mono truncate transition-colors ${
                              selected
                                ? "bg-gold/15 border-gold text-gold font-bold"
                                : "bg-[#0B0F17] border-[#1E2636] text-muted hover:text-ink"
                            }`}
                          >
                            {s.symbol}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </AccordionCard>

          {/* GROUP 4: Otonom Bütçe, Risk & Kaldıraç */}
          <AccordionCard
            groupId={4}
            aiTarget="autonomy-budget-group-4"
            title="4. Otonom Bütçe, Risk & Kaldıraç"
            mobileSubtitle={badge4Text}
            open={accordions[4]}
            onToggle={() => toggleGroup(4)}
            summaryBadge={
              <span className="hidden sm:inline-block px-2 py-0.5 rounded-full bg-[#0B0F17] border border-[#1E2636] text-[10px] font-mono text-gold whitespace-nowrap">
                {badge4Text}
              </span>
            }
          >
            {/* Row 1: Ayrılan Otonom Bütçe */}
            <div className="space-y-2 rounded-lg bg-[#0B0F17] border border-[#1E2636] p-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-medium text-ink inline-flex items-center gap-1.5 whitespace-nowrap">
                  <Wallet className="w-3.5 h-3.5 text-gold shrink-0" />
                  <span>Ayrılan Otonom Bütçe</span>
                </span>
                <div className="inline-flex shrink-0 rounded-lg border border-[#1E2636] bg-panel p-0.5 text-[11px] font-mono">
                  <button
                    type="button"
                    data-testid="budget-mode-fixed"
                    onClick={() =>
                      setDraft((d) => ({
                        ...d,
                        budget_mode: "FIXED_USD",
                        budget_value: d.budget_mode === "FIXED_USD" ? d.budget_value : 100,
                      }))
                    }
                    className={`h-7 px-2.5 rounded-md whitespace-nowrap shrink-0 transition-colors ${
                      draft.budget_mode === "FIXED_USD" ? "bg-[#151C26] text-gold font-bold" : "text-muted hover:text-ink"
                    }`}
                  >
                    Sabit ($1+)
                  </button>
                  <button
                    type="button"
                    data-testid="budget-mode-pct"
                    onClick={() => setDraft((d) => ({ ...d, budget_mode: "BALANCE_PCT", budget_value: 25 }))}
                    className={`h-7 px-2.5 rounded-md whitespace-nowrap shrink-0 transition-colors ${
                      draft.budget_mode === "BALANCE_PCT" ? "bg-[#151C26] text-gold font-bold" : "text-muted hover:text-ink"
                    }`}
                  >
                    Bakiye %
                  </button>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                <input
                  type="text"
                  inputMode="decimal"
                  data-testid="autonomy-budget-input"
                  value={budgetValText}
                  onFocus={() => setBudgetValFocused(true)}
                  onChange={(e) => {
                    const txt = normalizeDecimalDraft(e.target.value);
                    setBudgetValText(txt);
                    if (txt.endsWith(".")) return;
                    const p = parseLocaleNumber(txt);
                    if (txt.trim() !== "" && Number.isFinite(p) && p >= 1) {
                      const capped = draft.budget_mode === "BALANCE_PCT" ? Math.min(100, p) : p;
                      setDraft((d) => ({ ...d, budget_value: capped }));
                    }
                  }}
                  onBlur={() => {
                    setBudgetValFocused(false);
                    const p = parseLocaleNumber(budgetValText);
                    const rawClean = Number.isFinite(p) && budgetValText.trim() !== "" ? Math.max(1, Number(p.toFixed(2))) : 1;
                    const clean = draft.budget_mode === "BALANCE_PCT" ? Math.min(100, rawClean) : rawClean;
                    setBudgetValText(String(clean));
                    setDraft((d) => ({ ...d, budget_value: clean }));
                  }}
                  className="w-28 h-8 px-2.5 rounded-lg bg-panel border border-[#1E2636] font-mono text-xs text-ink outline-none focus:border-gold/60"
                />
                {(draft.budget_mode === "FIXED_USD" ? [10, 25, 50, 100, 500, 1000] : [25, 50, 100]).map((v) => (
                  <button
                    key={v}
                    type="button"
                    onClick={() => {
                      setBudgetValText(String(v));
                      setDraft((d) => ({ ...d, budget_value: v }));
                    }}
                    className={`h-8 px-2.5 rounded-lg border font-mono text-[11px] whitespace-nowrap transition-colors ${
                      draft.budget_value === v
                        ? "bg-[#151C26] border-gold text-gold font-bold"
                        : "bg-panel border-[#1E2636] text-muted hover:text-ink"
                    }`}
                  >
                    {draft.budget_mode === "FIXED_USD" ? `$${v.toLocaleString("en-US")}` : `%${v}`}
                  </button>
                ))}
              </div>
            </div>

            {/* Row 2: İşlem Başı Risk */}
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-[#0B0F17] border border-[#1E2636] px-3 py-2">
              <span className="text-xs font-medium text-ink whitespace-nowrap">İşlem Başı Risk</span>
              <div className="flex flex-wrap items-center gap-1.5">
                {[0.5, 1.0, 2.0].map((r) => (
                  <button
                    key={r}
                    type="button"
                    onClick={() => setDraft((d) => ({ ...d, risk_mode: "RISK_PCT", risk_value: r }))}
                    className={`h-7 px-2.5 rounded-lg border font-mono text-[11px] whitespace-nowrap transition-colors ${
                      draft.risk_mode === "RISK_PCT" && draft.risk_value === r
                        ? "bg-[#151C26] border-gold text-gold font-bold"
                        : "bg-panel border-[#1E2636] text-muted hover:text-ink"
                    }`}
                  >
                    %{r}
                  </button>
                ))}
                <button
                  type="button"
                  onClick={() => {
                    const nextVal = draft.risk_mode === "FIXED_MARGIN_USD" ? draft.risk_value : 10;
                    setFixedMarginText(String(nextVal));
                    setDraft((d) => ({ ...d, risk_mode: "FIXED_MARGIN_USD", risk_value: nextVal }));
                  }}
                  className={`h-7 px-2.5 rounded-lg border font-mono text-[11px] whitespace-nowrap transition-colors ${
                    draft.risk_mode === "FIXED_MARGIN_USD"
                      ? "bg-[#151C26] border-gold text-gold font-bold"
                      : "bg-panel border-[#1E2636] text-muted hover:text-ink"
                  }`}
                >
                  Sabit $
                </button>
                {draft.risk_mode === "FIXED_MARGIN_USD" && (
                  <input
                    type="text"
                    inputMode="decimal"
                    value={fixedMarginText}
                    onFocus={() => setFixedMarginFocused(true)}
                    onChange={(e) => {
                      const txt = normalizeDecimalDraft(e.target.value);
                      setFixedMarginText(txt);
                      if (txt.endsWith(".")) return;
                      const p = parseLocaleNumber(txt);
                      if (txt.trim() !== "" && Number.isFinite(p) && p >= 1) {
                        setDraft((d) => ({ ...d, risk_value: p }));
                      }
                    }}
                    onBlur={() => {
                      setFixedMarginFocused(false);
                      const p = parseLocaleNumber(fixedMarginText);
                      const clean =
                        Number.isFinite(p) && fixedMarginText.trim() !== ""
                          ? Math.max(1, Number(p.toFixed(2)))
                          : 1;
                      setFixedMarginText(String(clean));
                      setDraft((d) => ({ ...d, risk_value: clean }));
                    }}
                    className="w-20 h-7 px-2 rounded-lg bg-panel border border-[#1E2636] font-mono text-[11px] text-ink outline-none focus:border-gold/60"
                  />
                )}
              </div>
            </div>

            {/* Row 3: Maks. Kaldıraç */}
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-[#0B0F17] border border-[#1E2636] px-3 py-2">
              <span className="text-xs font-medium text-ink whitespace-nowrap">Maks. Kaldıraç</span>
              <div className="flex flex-wrap items-center gap-1.5">
                {LEVERAGE_PILLS.map((lv) => (
                  <button
                    key={lv.label}
                    type="button"
                    onClick={() => setDraft((d) => ({ ...d, max_leverage: lv.value }))}
                    className={`h-7 px-2.5 rounded-lg border font-mono text-[11px] whitespace-nowrap transition-colors ${
                      draft.max_leverage === lv.value
                        ? "bg-[#151C26] border-gold text-gold font-bold"
                        : "bg-panel border-[#1E2636] text-muted hover:text-ink"
                    }`}
                  >
                    {lv.label}
                  </button>
                ))}
              </div>
            </div>
          </AccordionCard>

          {/* GROUP 5: Eşzamanlı İşlem Limiti & Koruma Kalkanları */}
          <AccordionCard
            groupId={5}
            title="5. Eşzamanlı İşlem Limiti & Koruma Kalkanları"
            mobileSubtitle={badge5Text}
            open={accordions[5]}
            onToggle={() => toggleGroup(5)}
            summaryBadge={
              <span className="hidden sm:inline-block px-2 py-0.5 rounded-full bg-[#0B0F17] border border-[#1E2636] text-[10px] font-mono text-ink whitespace-nowrap">
                {badge5Text}
              </span>
            }
          >
            {/* Limit Scope Switch + Count Pills */}
            <div className="space-y-2 rounded-lg bg-[#0B0F17] border border-[#1E2636] p-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-medium text-ink inline-flex items-center gap-1.5 whitespace-nowrap">
                  <SlidersHorizontal className="w-3.5 h-3.5 text-gold shrink-0" />
                  <span>Açık Pozisyon Limiti</span>
                </span>
                <div className="inline-flex shrink-0 rounded-lg border border-[#1E2636] bg-panel p-0.5 text-[11px] font-mono">
                  {(
                    [
                      ["GLOBAL", "Toplu Limit"],
                      ["PER_PAIR", "Parite Başına Bireysel"],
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
                      className={`h-7 px-2.5 rounded-md whitespace-nowrap shrink-0 transition-colors ${
                        draft.position_limit_mode === mode
                          ? "bg-[#151C26] text-gold font-bold"
                          : "text-muted hover:text-ink"
                      }`}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                {draft.position_limit_mode === "GLOBAL" ? (
                  [
                    { v: 1, lbl: "Maks. 1" },
                    { v: 3, lbl: "Maks. 3" },
                    { v: 5, lbl: "Maks. 5" },
                    { v: 10, lbl: "Maks. 10" },
                    { v: null, lbl: "Sınırsız" },
                  ].map((item) => (
                    <button
                      key={item.lbl}
                      type="button"
                      onClick={() => setDraft((d) => ({ ...d, position_limit_count: item.v }))}
                      className={`h-7 px-2.5 rounded-lg border font-mono text-[11px] whitespace-nowrap transition-colors ${
                        draft.position_limit_count === item.v
                          ? "bg-[#151C26] border-gold text-gold font-bold"
                          : "bg-panel border-[#1E2636] text-muted hover:text-ink"
                      }`}
                    >
                      {item.lbl}
                    </button>
                  ))
                ) : (
                  <>
                    {[1, 2, 3].map((v) => (
                      <button
                        key={v}
                        type="button"
                        onClick={() => setDraft((d) => ({ ...d, position_limit_count: v }))}
                        className={`h-7 px-3 rounded-lg border font-mono text-[11px] whitespace-nowrap transition-colors ${
                          draft.position_limit_count === v
                            ? "bg-[#151C26] border-gold text-gold font-bold"
                            : "bg-panel border-[#1E2636] text-muted hover:text-ink"
                        }`}
                      >
                        Parite Başı {v}
                      </button>
                    ))}
                    <div className="flex items-center gap-1.5 ml-auto">
                      <span className="text-[11px] text-muted whitespace-nowrap">Genel Tavan:</span>
                      <input
                        type="text"
                        inputMode="numeric"
                        placeholder="Sınırsız"
                        value={draft.global_safety_cap ?? ""}
                        onChange={(e) => {
                          const raw = normalizeDecimalDraft(e.target.value);
                          const num = parseLocaleNumber(raw);
                          setDraft((d) => ({
                            ...d,
                            global_safety_cap: raw && Number.isFinite(num) ? Math.max(1, Math.floor(num)) : null,
                          }));
                        }}
                        className="w-20 h-7 px-2 rounded-lg bg-panel border border-[#1E2636] font-mono text-[11px] text-ink placeholder:text-muted/60"
                      />
                    </div>
                  </>
                )}
              </div>
            </div>

            {/* Daily Loss Limit Row */}
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-[#0B0F17] border border-[#1E2636] px-3 py-2">
              <span className="text-xs font-medium text-ink whitespace-nowrap">Günlük Zarar Kilidi</span>
              <div className="flex flex-wrap items-center gap-1.5">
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
                    className={`h-7 px-2.5 rounded-lg border font-mono text-[11px] whitespace-nowrap transition-colors ${
                      draft.daily_loss_limit_pct === dl.v
                        ? "bg-[#151C26] border-gold text-gold font-bold"
                        : "bg-panel border-[#1E2636] text-muted hover:text-ink"
                    }`}
                  >
                    {dl.lbl}
                  </button>
                ))}
              </div>
            </div>

            {/* 3 Clean Structured Protection Toggle Rows */}
            <div className="space-y-1.5">
              {(
                [
                  [
                    "block_same_direction_duplicate",
                    "Aynı Yönde Çift Giriş Engeli",
                    "Açık pozisyonla aynı yönde ikinci otomatik girişi engeller.",
                  ],
                  [
                    "block_quarantined_pairs",
                    "Karantina Paritelerini Engelle",
                    "Walk-Forward performansından elenen paritelerde otomatik emir açmaz.",
                  ],
                  [
                    "news_shield_enabled",
                    "Haber Kalkanı (±15dk Kritik Veri)",
                    "Yüksek etkili makro veri duyuruları sırasında yeni otomatik emirleri durdurur.",
                  ],
                ] as const
              ).map(([field, title, caption]) => {
                const on = Boolean(draft[field]);
                return (
                  <div
                    key={field}
                    data-testid={`shield-row-${field}`}
                    data-ai-target={field === "block_quarantined_pairs" ? "quarantine-shield-row" : undefined}
                    className="rounded-lg bg-[#0B0F17] border border-[#1E2636] px-3 py-2 flex items-center justify-between gap-3"
                  >
                    <div className="min-w-0">
                      <div className="text-xs font-medium text-ink flex items-center gap-1.5">
                        <Shield className="w-3.5 h-3.5 text-muted shrink-0" />
                        <span className="truncate">{title}</span>
                      </div>
                      <div className="text-[10px] text-muted truncate pl-5">{caption}</div>
                    </div>
                    <CompactSwitch
                      checked={on}
                      ariaLabel={title}
                      onChange={() => setDraft((d) => ({ ...d, [field]: !on }))}
                    />
                  </div>
                );
              })}
            </div>
          </AccordionCard>

          {feedback && (
            <div
              className={`px-3 py-2 rounded-lg border text-xs font-mono ${
                feedback.tone === "ok"
                  ? "bg-long/10 border-long/40 text-long"
                  : "bg-short/10 border-short/40 text-short"
              }`}
            >
              {feedback.msg}
            </div>
          )}
        </div>

        {/* Calm Sticky Footer Bar */}
        <div className="sticky bottom-0 z-10 bg-panel/95 backdrop-blur border-t border-[#1E2636] px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2">
          <span className="text-[11px] font-mono text-muted truncate">{compactSummary}</span>

          <div className="flex items-center gap-2 ml-auto shrink-0">
            {selectedId !== "NEW" && accounts.length > 1 && (
              <button
                type="button"
                data-ai-target="account-delete-btn"
                onClick={() => void handleDelete()}
                className="h-8 px-2.5 rounded-lg bg-short/10 hover:bg-short/20 border border-short/40 text-short text-xs inline-flex items-center gap-1 whitespace-nowrap"
              >
                <Trash2 className="w-3.5 h-3.5" />
                <span>Sil</span>
              </button>
            )}
            <button
              type="submit"
              disabled={saving}
              className="h-8 px-3.5 rounded-lg bg-gold hover:bg-gold/90 text-canvas text-xs font-bold inline-flex items-center gap-1.5 transition-colors disabled:opacity-50 whitespace-nowrap"
            >
              <Save className="w-3.5 h-3.5" />
              <span>{saving ? "Kaydediliyor..." : "Değişiklikleri Kaydet"}</span>
            </button>
          </div>
        </div>
      </form>
    </section>
  );
}
