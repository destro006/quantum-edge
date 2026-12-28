"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { BarChart2, Brain } from "lucide-react";
import { useSizeDisplayMode } from "@/components/MT5LotPicker";
import {
  normalizeOrderLevelsForDirection,
  PersonalActionDock,
  type EditableOrderLevels,
} from "@/components/personal/PersonalActionDock";
import { PersonalBottomDock } from "@/components/personal/PersonalBottomDock";
import { PersonalBuySellModal } from "@/components/personal/PersonalBuySellModal";
import { PersonalChart } from "@/components/personal/PersonalChart";
import { PersonalDrawers, type PersonalDrawerTab } from "@/components/personal/PersonalDrawers";
import { PersonalFoldableHub } from "@/components/personal/PersonalFoldableHub";
import { PersonalParameterModal } from "@/components/personal/PersonalParameterModal";
import { PersonalTopBar } from "@/components/personal/PersonalTopBar";
import { PersonalWatchlistRail } from "@/components/personal/PersonalWatchlistRail";
import { RealBrokerRequiredPrompt } from "@/components/RealBrokerRequiredPrompt";
import {
  saveSharedPairContext,
  type TestOrderDraftHandoff,
} from "@/components/WorkspaceSwitcher";
import { useFoldableCockpit } from "@/hooks/useFoldableCockpit";
import { PERSONAL_DEFAULT_VIEW, readPersonalLastView, savePersonalLastView } from "@/lib/personalLastView";
import { effectiveViewPrefs, usePersonalViewPrefs } from "@/lib/personalViewPrefs";
import { computeReconnectDelayMs, getWsBase, isRealBrokerRequiredError } from "@/lib/api";
import { attachWsWakeAndHeartbeat } from "@/lib/wsHeartbeat";
import {
  DEFAULT_TRADE_USD,
  evaluateOpenPositionDistress,
  formatLotLabel,
  formatUsdAmount,
  getLotSpec,
  normalizeLot,
  usdPerPriceUnitPerLot,
  type Mt5MarginLeverage,
} from "@/lib/lots";
import {
  personalApi,
  type PersonalConfig,
  type PersonalInstrument,
  type PersonalSignalsResponse,
  type PersonalStateResponse,
} from "@/lib/personalApi";
import { BUDGET_EVENT, useDefaultBudgetUsd } from "@/lib/memberPrefs";
import { fmtFixed, isFiniteNum } from "@/lib/numFormat";

const FALLBACK_CONFIG: PersonalConfig = {
  enabled_pairs: ["BTC/USDT", "ETH/USDT", "XAUUSD"],
  default_symbol: "XAUUSD",
  default_timeframe: "5m",
  autonomous_mode: false,
  execution_mode: "PAPER",
  risk_pct: 0.5,
  max_leverage: 3,
  order_budget_usd: 100,
  paper_starting_balance_usd: 100,
  ai_support_enabled: false,
  ai_filter_in_autonomous: false,
  show_tp_sl_lines: true,
  show_past_markers: true,
  show_buy_sell_signals: true,
  buy_sell_ai_mode: false,
  show_supertrend: true,
  show_rsi_bands: true,
  show_stoch_rsi: false,
  indicators_config: [],
  strategy_params: {
    min_rr: 1.65,
    sl_atr_mult: 1.35,
    tp1_rr_mult: 1.65,
    tp2_rr_mult: 2.75,
    sensitivity: "BALANCED",
    max_fee_erosion_pct: 15,
    rsi_exhaust_period: 4,
    rsi_overbought: 78,
    rsi_oversold: 22,
  },
};

let _cachedPersonalState: PersonalStateResponse | null = null;
const _personalSignalsLru = new Map<string, PersonalSignalsResponse>();
const MAX_PERSONAL_LRU = 12;

function getPersonalSignalsLru(key: string): PersonalSignalsResponse | undefined {
  const hit = _personalSignalsLru.get(key);
  if (hit) {
    _personalSignalsLru.delete(key);
    _personalSignalsLru.set(key, hit);
  }
  return hit;
}

function setPersonalSignalsLru(key: string, val: PersonalSignalsResponse): void {
  if (_personalSignalsLru.has(key)) {
    _personalSignalsLru.delete(key);
  } else if (_personalSignalsLru.size >= MAX_PERSONAL_LRU) {
    const oldest = _personalSignalsLru.keys().next().value;
    if (oldest !== undefined) _personalSignalsLru.delete(oldest);
  }
  _personalSignalsLru.set(key, val);
}

export function PersonalWorkspaceView() {
  const { isFoldableUnfolded, isLandscapePhone } = useFoldableCockpit();
  const { prefs: viewPrefs } = usePersonalViewPrefs();
  const view = effectiveViewPrefs(viewPrefs, isLandscapePhone);
  const [sizeMode] = useSizeDisplayMode();
  const isLotMode = sizeMode === "LOT";

  const [state, setState] = useState<PersonalStateResponse | null>(() => _cachedPersonalState);
  // Personal opens on what was chosen here last on this device (first start: XAUUSD, daily candles). The
  // first render uses the defaults (same as the server render); the saved view is applied right after mount.
  const [selectedSymbol, setSelectedSymbol] = useState<string>(PERSONAL_DEFAULT_VIEW.symbol);
  const [timeframe, setTimeframe] = useState<string>(PERSONAL_DEFAULT_VIEW.timeframe);
  const [signalData, setSignalData] = useState<PersonalSignalsResponse | null>(
    () => getPersonalSignalsLru(`${PERSONAL_DEFAULT_VIEW.symbol}:${PERSONAL_DEFAULT_VIEW.timeframe}`) ?? null
  );
  // Target of the after-mount restore; nothing is saved until the screen shows it (so the defaults of the first
  // render, or a re-run of the effects, can never overwrite the saved view)
  const pendingRestoreRef = useRef<{ symbol: string; timeframe: string } | null | undefined>(undefined);
  useEffect(() => {
    const pending = pendingRestoreRef.current;
    if (pending === undefined) return;
    if (pending !== null) {
      const reached = selectedSymbol === pending.symbol && timeframe === pending.timeframe;
      const stillDefaults =
        selectedSymbol === PERSONAL_DEFAULT_VIEW.symbol && timeframe === PERSONAL_DEFAULT_VIEW.timeframe;
      // Wait while the first render's defaults are still on screen; any other value means the restore
      // happened or was corrected (e.g. a pair that no longer exists) and is saved from now on
      if (!reached && stillDefaults) return;
      pendingRestoreRef.current = null;
    }
    savePersonalLastView({ symbol: selectedSymbol, timeframe });
  }, [selectedSymbol, timeframe]);

  const [drawer, setDrawer] = useState<PersonalDrawerTab>("none");
  const [drawerSubTab, setDrawerSubTab] = useState<"positions" | "accounts">("accounts");
  const [paramModalOpen, setParamModalOpen] = useState(false);
  const [buySellModalOpen, setBuySellModalOpen] = useState(false);

  const [watchlistCollapsed, setWatchlistCollapsed] = useState(false);
  const [hasCustomPairOrder, setHasCustomPairOrder] = useState<boolean>(false);
  useEffect(() => {
    try {
      setHasCustomPairOrder(window.localStorage.getItem("qe:personal-custom-pair-order") === "1");
    } catch {
      setHasCustomPairOrder(false);
    }
  }, []);
  const [actionCollapsed, setActionCollapsed] = useState(false);
  const [foldableSplitOpen, setFoldableSplitOpen] = useState(true);
  const [mobileWatchlistOpen, setMobileWatchlistOpen] = useState(false);
  const [mobileActionOpen, setMobileActionOpen] = useState(false);
  const [mobileActionFocus, setMobileActionFocus] = useState<"trade" | "ai">("trade");
  const [mobilePreferredSide, setMobilePreferredSide] = useState<"BUY" | "SELL" | null>(null);

  const [editableLevels, setEditableLevels] = useState<EditableOrderLevels | null>(null);
  const [levelSyncMode, setLevelSyncMode] = useState<"live" | "locked">("live");
  const [lotBySymbol, setLotBySymbol] = useState<Record<string, number>>({});
  const [usdBySymbol, setUsdBySymbol] = useState<Record<string, number>>({});
  const defaultUsd = useDefaultBudgetUsd();
  useEffect(() => {
    const reset = () => setUsdBySymbol({}); // a new default budget re-fills the tickets
    window.addEventListener(BUDGET_EVENT, reset);
    return () => window.removeEventListener(BUDGET_EVENT, reset);
  }, []);
  const [mt5MarginLeverage, setMt5MarginLeverage] = useState<Mt5MarginLeverage>(200);
  const [testRunning, setTestRunning] = useState(false);
  const [showTestMarkers, setShowTestMarkers] = useState(false);
  const [ordering, setOrdering] = useState(false);
  const [realBrokerPrompt, setRealBrokerPrompt] = useState<{
    messageTr?: string;
    draft: TestOrderDraftHandoff;
  } | null>(null);
  const [toast, setToast] = useState<{ msg: string; tone: "ok" | "err" } | null>(null);
  const [wsKillSwitch, setWsKillSwitch] = useState<boolean | null>(null);
  const configReqSeqRef = useRef(0);
  const requestedInitialSymRef = useRef<string | null>(null);
  const distressAlertedRef = useRef<Set<string>>(new Set());
  const [liveTicks, setLiveTicks] = useState<
    Record<
      string,
      {
        price: number;
        bid: number;
        ask: number;
        timestamp: number;
        change_24h_pct?: number;
        status?: string;
        market_open?: boolean;
        reopens_at_tr?: string;
        is_fallback?: boolean;
      }
    >
  >({});

  const flashToast = useCallback((msg: string, tone: "ok" | "err" = "ok") => {
    setToast({ msg, tone });
    setTimeout(() => setToast(null), 3200);
  }, []);

  const refreshState = useCallback(async () => {
    const seqAtStart = configReqSeqRef.current;
    try {
      const s = await personalApi.getState();
      if (configReqSeqRef.current !== seqAtStart) {
        return;
      }
      const reqSym = requestedInitialSymRef.current;
      const validAll = s.all_pairs.some((p) => p.symbol === reqSym);
      if (reqSym && validAll && !s.config.enabled_pairs.includes(reqSym)) {
        const nextPairs = [reqSym, ...s.config.enabled_pairs];
        requestedInitialSymRef.current = null;
        setState({
          ...s,
          config: { ...s.config, enabled_pairs: nextPairs },
        });
        setSelectedSymbol(reqSym);
        void personalApi.updateConfig({ enabled_pairs: nextPairs }).catch(() => {});
        return;
      }
      requestedInitialSymRef.current = null;
      _cachedPersonalState = s;
      setState(s);
      setSelectedSymbol((prev) =>
        s.config.enabled_pairs.includes(prev) || s.all_pairs.some((p) => p.symbol === prev)
          ? prev
          : s.config.default_symbol
      );
    } catch {
      // preserve current UI cleanly
    }
  }, []);

  const refreshChart = useCallback(
    async (sym: string, tf: string, includeAi?: boolean) => {
      const lruKey = `${sym}:${tf}`;
      const cached = getPersonalSignalsLru(lruKey);
      if (cached) {
        setSignalData((prev) => (prev?.symbol === sym && prev?.timeframe === tf ? prev : cached));
      }
      try {
        const sigs = await personalApi.getSignals(sym, tf, includeAi);
        setPersonalSignalsLru(lruKey, sigs);
        setSignalData(sigs);
      } catch {
        // ignore transient fetch errors
      }
    },
    []
  );

  useEffect(() => {
    try {
      const qs = new URLSearchParams(window.location.search);
      const symParam = qs.get("symbol")?.trim().toUpperCase();
      const tfParam = qs.get("tf")?.trim().toLowerCase();
      // An explicit link (?symbol / ?tf) wins; otherwise the last Personal view. Pro / Test choices do not count.
      const last = readPersonalLastView();
      const targetSym = symParam || last.symbol;
      const targetTf = tfParam || last.timeframe;
      if (pendingRestoreRef.current === undefined) {
        const okTf = ["1m", "5m", "10m", "15m", "30m", "1h", "4h", "1d"].includes(targetTf) ? targetTf : timeframe;
        pendingRestoreRef.current = { symbol: targetSym, timeframe: okTf };
      }
      if (targetSym) {
        requestedInitialSymRef.current = targetSym;
        setSelectedSymbol(targetSym);
      }
      if (targetTf && ["1m", "5m", "10m", "15m", "30m", "1h", "4h", "1d"].includes(targetTf)) {
        setTimeframe(targetTf);
      }
    } catch {
      // ignore
    }
    if (pendingRestoreRef.current === undefined) pendingRestoreRef.current = null;
    void refreshState();
  }, [refreshState]);

  const cfg = useMemo<PersonalConfig>(() => {
    if (!state?.config) return FALLBACK_CONFIG;
    return {
      ...FALLBACK_CONFIG,
      ...state.config,
      strategy_params: {
        ...FALLBACK_CONFIG.strategy_params,
        ...(state.config.strategy_params || {}),
      },
    };
  }, [state?.config]);

  // Reset level sync mode to live when symbol changes
  useEffect(() => {
    setLevelSyncMode("live");
  }, [selectedSymbol]);

  const isCardVisible = mobileActionOpen || !actionCollapsed || (isFoldableUnfolded && foldableSplitOpen);

  useEffect(() => {
    const wantAi = Boolean(cfg.ai_support_enabled || cfg.buy_sell_ai_mode);
    void refreshChart(selectedSymbol, timeframe, wantAi);
    const pollMs = isCardVisible ? 2500 : 8000;
    const timer = setInterval(
      () => void refreshChart(selectedSymbol, timeframe, wantAi),
      pollMs
    );
    return () => clearInterval(timer);
  }, [selectedSymbol, timeframe, cfg.ai_support_enabled, cfg.buy_sell_ai_mode, isCardVisible, refreshChart]);

  useEffect(() => {
    saveSharedPairContext(selectedSymbol, timeframe);
    window.dispatchEvent(
      new CustomEvent("qe:personal-context", {
        detail: { symbol: selectedSymbol, timeframe },
      })
    );
  }, [selectedSymbol, timeframe]);

  useEffect(() => {
    const onEffects = (ev: Event) => {
      const eff = (ev as CustomEvent<{
        select_symbol?: string;
        select_timeframe?: string;
        open_drawer?: PersonalDrawerTab | null;
        refresh_personal?: boolean;
      }>).detail;
      if (!eff) return;
      const nextSym = eff.select_symbol || selectedSymbol;
      const nextTf = eff.select_timeframe || timeframe;
      if (eff.select_symbol) setSelectedSymbol(eff.select_symbol);
      if (eff.select_timeframe) setTimeframe(eff.select_timeframe);
      if (eff.open_drawer) setDrawer(eff.open_drawer);
      if (eff.refresh_personal) {
        void refreshState();
        void refreshChart(nextSym, nextTf, Boolean(cfg.ai_support_enabled || cfg.buy_sell_ai_mode));
      }
    };

    const onSpotlightPrepare = (ev: Event) => {
      const sp = (ev as CustomEvent<{
        drawer?: PersonalDrawerTab | null;
        drawer_subtab?: "positions" | "accounts" | null;
        mobile_sheet?: string | null;
      }>).detail;
      if (!sp) return;
      if (sp.drawer_subtab) setDrawerSubTab(sp.drawer_subtab);
      if (sp.drawer) setDrawer(sp.drawer);
      if (sp.mobile_sheet === "personal_action" && window.innerWidth < 700) {
        setMobileActionFocus("trade");
        setMobileActionOpen(true);
      }
    };

    window.addEventListener("qe:specialist-effects", onEffects);
    window.addEventListener("qe:spotlight-prepare", onSpotlightPrepare);
    return () => {
      window.removeEventListener("qe:specialist-effects", onEffects);
      window.removeEventListener("qe:spotlight-prepare", onSpotlightPrepare);
    };
  }, [cfg.ai_support_enabled, cfg.buy_sell_ai_mode, refreshChart, refreshState, selectedSymbol, timeframe]);

  // Scoped 60fps WebSocket tick listener with exponential backoff & instant mobile wake reconnect
  useEffect(() => {
    let ws: WebSocket | null = null;
    let alive = true;
    let attempt = 0;
    let timer: ReturnType<typeof setTimeout> | null = null;

    const connect = () => {
      if (!alive) return;
      if (timer) {
        clearTimeout(timer);
        timer = null;
      }
      try {
        ws?.close();
      } catch {
        // ignore
      }
      ws = new WebSocket(getWsBase());
      ws.onopen = () => {
        attempt = 0;
        wakeHandle.markRx();
      };
      ws.onmessage = (evt) => {
        wakeHandle.markRx();
        try {
          const msg = JSON.parse(evt.data);
          if (msg.type === "pong") return;
          if (msg.type === "ping") {
            try {
              ws?.send(JSON.stringify({ type: "pong" }));
            } catch {
              // ignore
            }
            return;
          }
          if (msg.type === "kill_switch_update" && msg.data) {
            setWsKillSwitch(Boolean(msg.data.kill_switch_active));
            return;
          }
          if (msg.type === "trigger_alert_fired" && msg.data?.message_tr) {
            flashToast(String(msg.data.message_tr), "ok");
            return;
          }
          if ((msg.type === "tick_batch" || msg.type === "ticks_delta") && Array.isArray(msg.data?.ticks)) {
            if (msg.type === "ticks_delta") {
              setLiveTicks((prev) => {
                const next = { ...prev };
                for (const tk of msg.data.ticks) {
                  next[tk.symbol] = {
                    price: Number(tk.price),
                    bid: Number(tk.bid),
                    ask: Number(tk.ask),
                    timestamp: Number(tk.timestamp || Math.floor(Date.now() / 1000)),
                    change_24h_pct: Number(tk.change_24h_pct ?? 0),
                    status: tk.status ? String(tk.status) : undefined,
                    market_open: typeof tk.market_open === "boolean" ? tk.market_open : undefined,
                    reopens_at_tr: tk.reopens_at_tr ? String(tk.reopens_at_tr) : undefined,
                    is_fallback: Boolean(tk.is_fallback),
                  };
                }
                return next;
              });
              return;
            }
            const next: Record<
              string,
              {
                price: number;
                bid: number;
                ask: number;
                timestamp: number;
                change_24h_pct?: number;
                status?: string;
                market_open?: boolean;
                reopens_at_tr?: string;
                is_fallback?: boolean;
              }
            > = {};
            for (const tk of msg.data.ticks) {
              next[tk.symbol] = {
                price: Number(tk.price),
                bid: Number(tk.bid),
                ask: Number(tk.ask),
                timestamp: Number(tk.timestamp || Math.floor(Date.now() / 1000)),
                change_24h_pct: Number(tk.change_24h_pct ?? 0),
                status: tk.status ? String(tk.status) : undefined,
                market_open: typeof tk.market_open === "boolean" ? tk.market_open : undefined,
                reopens_at_tr: tk.reopens_at_tr ? String(tk.reopens_at_tr) : undefined,
                is_fallback: Boolean(tk.is_fallback),
              };
            }
            setLiveTicks(next);
          }
        } catch {
          // ignore
        }
      };
      ws.onclose = () => {
        if (!alive) return;
        const waitMs = computeReconnectDelayMs(attempt++);
        timer = setTimeout(connect, waitMs);
      };
      ws.onerror = () => ws?.close();
    };

    const wakeHandle = attachWsWakeAndHeartbeat({
      getWs: () => ws,
      reconnectNow: () => {
        if (!alive) return;
        attempt = 0;
        connect();
      },
      onDeltaSync: () => {
        if (!alive) return;
        void refreshState();
        void refreshChart(selectedSymbol, timeframe, Boolean(cfg.ai_support_enabled || cfg.buy_sell_ai_mode));
      },
    });

    connect();
    return () => {
      alive = false;
      wakeHandle.dispose();
      if (timer) clearTimeout(timer);
      ws?.close();
    };
  }, [cfg.ai_support_enabled, cfg.buy_sell_ai_mode, refreshChart, refreshState, selectedSymbol, timeframe]);

  const handleUpdateConfig = async (patch: Partial<PersonalConfig>) => {
    try {
      const updated = await personalApi.updateConfig(patch);
      setState((prev) => (prev ? { ...prev, config: updated } : prev));
      void refreshState();
      void refreshChart(
        selectedSymbol,
        timeframe,
        Boolean(updated.ai_support_enabled || updated.buy_sell_ai_mode)
      );
    } catch {
      flashToast("Ayar kaydedilemedi", "err");
    }
  };

  const handleResetPaper = async (newBal?: number) => {
    try {
      const freshState = await personalApi.resetPaperAccount(newBal);
      setState(freshState);
      flashToast(
        `Simülasyon hesabı ve geçmiş sıfırlandı ($${fmtFixed(freshState.paper_summary?.starting_balance_usd ?? newBal ?? 100, 2, "100.00")})`
      );
    } catch {
      flashToast("Simülasyon hesabı sıfırlanamadı", "err");
    }
  };

  const handleReorderPairs = async (nextOrder: string[], markCustom = true) => {
    const cleanOrder = Array.from(new Set(nextOrder)).filter(Boolean);
    if (cleanOrder.length === 0) return;
    if (markCustom) {
      setHasCustomPairOrder(true);
      try {
        window.localStorage.setItem("qe:personal-custom-pair-order", "1");
        window.localStorage.setItem("qe:personal-custom-pair-list", JSON.stringify(cleanOrder));
      } catch {
        // ignore storage quota errors
      }
    }
    const reqId = ++configReqSeqRef.current;

    setState((prev) => {
      if (!prev) return prev;
      const bySym = new Map(prev.instruments.map((inst) => [inst.symbol, inst]));
      const orderedInsts = cleanOrder
        .map((sym) => bySym.get(sym))
        .filter((item): item is PersonalInstrument => Boolean(item));
      return {
        ...prev,
        config: { ...prev.config, enabled_pairs: cleanOrder },
        instruments: orderedInsts,
      };
    });

    try {
      const updated = await personalApi.updateConfig({ enabled_pairs: cleanOrder });
      if (configReqSeqRef.current !== reqId) return;
      setState((prev) => (prev ? { ...prev, config: updated } : prev));
    } catch {
      flashToast("Sıralama kaydedilemedi", "err");
      configReqSeqRef.current += 1;
      void refreshState();
    }
  };

  const handleRemovePair = async (sym: string) => {
    const cur = state?.config.enabled_pairs ?? cfg.enabled_pairs;
    if (!cur.includes(sym)) return;
    if (cur.length <= 1) {
      flashToast("En az 1 parite aktif kalmalı", "err");
      return;
    }

    const nextOrder = cur.filter((s) => s !== sym);
    const curDefault = state?.config.default_symbol ?? cfg.default_symbol;
    const nextDefault = curDefault === sym ? nextOrder[0] : curDefault;
    const nextSelected = selectedSymbol === sym ? nextOrder[0] : selectedSymbol;

    if (selectedSymbol === sym) {
      setSelectedSymbol(nextSelected);
    }

    const reqId = ++configReqSeqRef.current;
    setState((prev) => {
      if (!prev) return prev;
      return {
        ...prev,
        config: {
          ...prev.config,
          enabled_pairs: nextOrder,
          default_symbol: nextDefault,
        },
        instruments: prev.instruments.filter((inst) => inst.symbol !== sym),
      };
    });

    try {
      const updated = await personalApi.updateConfig({
        enabled_pairs: nextOrder,
        default_symbol: nextDefault,
      });
      if (configReqSeqRef.current !== reqId) return;
      setState((prev) => (prev ? { ...prev, config: updated } : prev));
    } catch {
      flashToast("Parite kaldırılamadı", "err");
      configReqSeqRef.current += 1;
      void refreshState();
    }
  };

  const handleTogglePair = async (sym: string) => {
    const cur = state?.config.enabled_pairs ?? cfg.enabled_pairs;
    if (cur.includes(sym)) {
      await handleRemovePair(sym);
      return;
    }

    const nextOrder = [...cur, sym];
    const reqId = ++configReqSeqRef.current;

    setState((prev) => {
      if (!prev) return prev;
      const meta = prev.all_pairs.find((p) => p.symbol === sym);
      const tk = liveTicks[sym];
      const decimals =
        sym === "BTC/USDT" || sym === "XAUUSD" || sym === "NAS100" || sym === "US30" || sym === "XAGUSD"
          ? 2
          : sym.includes("JPY")
            ? 3
            : sym.includes("DOGE") || sym.includes("XRP")
              ? 4
              : sym.includes("/")
                ? 2
                : 5;
      const placeholder: PersonalInstrument = {
        symbol: sym,
        display_name: meta?.display_name ?? sym,
        asset_class: meta?.asset_class ?? "FOREX",
        decimals,
        price: tk?.price ?? null,
        daily_change_pct: tk?.change_24h_pct ?? 0,
        status: tk ? "LIVE" : "WAIT",
        trend_bias: "İZLE",
      };
      const alreadyHas = prev.instruments.some((i) => i.symbol === sym);
      return {
        ...prev,
        config: { ...prev.config, enabled_pairs: nextOrder },
        instruments: alreadyHas ? prev.instruments : [...prev.instruments, placeholder],
      };
    });

    try {
      await personalApi.updateConfig({ enabled_pairs: nextOrder });
      if (configReqSeqRef.current !== reqId) return;
      const fresh = await personalApi.getState();
      if (configReqSeqRef.current !== reqId) return;
      setState(fresh);
    } catch {
      flashToast("Parite eklenemedi", "err");
      configReqSeqRef.current += 1;
      void refreshState();
    }
  };

  const handleQuickOrder = async (
    direction: "BUY" | "SELL",
    opts: {
      lot_size?: number;
      budget_usd: number;
      risk_pct?: number;
      leverage: number;
      mt5_margin_leverage?: number;
      entry_price?: number;
      stop_loss?: number;
      tp1?: number;
      tp2?: number;
      ai_instant?: boolean;
    }
  ): Promise<{
    ok: boolean;
    code?: string;
    messageTr?: string;
    draft?: TestOrderDraftHandoff;
  }> => {
    if (ordering) return { ok: false };
    setOrdering(true);
    try {
      const { ai_instant, ...apiOpts } = opts;
      const trade = await personalApi.placeOrder({
        symbol: selectedSymbol,
        direction,
        timeframe,
        ...apiOpts,
      });
      const sizeStr =
        opts.lot_size && opts.lot_size > 0
          ? formatLotLabel(trade.symbol, trade.lot_size ?? trade.quantity)
          : formatUsdAmount(trade.margin_used ?? opts.budget_usd);
      const levStr = trade.broker_leverage_ratio || `${Math.round(trade.leverage)}x`;
      if (ai_instant) {
        flashToast(
          `✅ ${trade.symbol} ${direction} (${sizeStr}) AI seviyeleriyle açıldı · SL: ${trade.stop_loss} · TP1: ${trade.tp1}`
        );
      } else {
        flashToast(
          `${trade.symbol} ${direction} ${sizeStr} emri iletildi (${trade.broker} · ${levStr})`
        );
      }
      await refreshState();
      return { ok: true };
    } catch (err) {
      if (isRealBrokerRequiredError(err)) {
        const draftPayload: TestOrderDraftHandoff = {
          symbol: selectedSymbol,
          timeframe,
          direction,
          lot_size: opts.lot_size,
          budget_usd: opts.budget_usd,
          entry_price: opts.entry_price,
          stop_loss: opts.stop_loss,
          tp1: opts.tp1,
          tp2: opts.tp2,
          leverage: opts.leverage,
          mt5_margin_leverage: opts.mt5_margin_leverage,
          auto_execute: Boolean(opts.ai_instant),
        };
        if (opts.ai_instant) {
          return {
            ok: false,
            code: "REAL_BROKER_REQUIRED",
            messageTr: err.message_tr || err.message,
            draft: draftPayload,
          };
        }
        setRealBrokerPrompt({
          messageTr: err.message_tr || err.message,
          draft: draftPayload,
        });
        return { ok: false, code: "REAL_BROKER_REQUIRED" };
      }
      flashToast(err instanceof Error ? err.message : "Emir iletilemedi", "err");
      return { ok: false };
    } finally {
      setOrdering(false);
    }
  };

  const handleBreakevenTrade = async (id: string) => {
    try {
      await personalApi.breakevenPosition(id);
      await refreshState();
      flashToast("Stop seviyesi başabaşa (Giriş) çekildi 🛡️");
    } catch {
      flashToast("Başabaş güncellenemedi", "err");
    }
  };

  const handleRunTest = async () => {
    setTestRunning(true);
    try {
      await personalApi.runTest(timeframe === "1m" ? "5m" : timeframe);
      await refreshState();
      setShowTestMarkers(true);
      flashToast("Seçili pariteler için test tamamlandı");
    } catch {
      flashToast("Test çalıştırılamadı", "err");
    } finally {
      setTestRunning(false);
    }
  };

  const handleCloseTrade = async (id: string) => {
    try {
      await personalApi.closePosition(id);
      await refreshState();
      flashToast("Pozisyon kapatıldı");
    } catch {
      flashToast("Kapatılamadı", "err");
    }
  };

  const activeTick = liveTicks[selectedSymbol];
  const rawCurPrice = activeTick?.price ?? signalData?.tick?.price;
  const curPrice = isFiniteNum(rawCurPrice) ? rawCurPrice : undefined;
  const rawCurAsk = activeTick?.ask ?? signalData?.tick?.ask ?? curPrice;
  const curAsk = isFiniteNum(rawCurAsk) ? rawCurAsk : curPrice;
  const rawCurBid = activeTick?.bid ?? signalData?.tick?.bid ?? curPrice;
  const curBid = isFiniteNum(rawCurBid) ? rawCurBid : curPrice;
  const rawCurChg = activeTick?.change_24h_pct ?? signalData?.tick?.change_24h_pct ?? 0;
  const curChg = isFiniteNum(rawCurChg) ? rawCurChg : 0;
  const dec = isFiniteNum(signalData?.decimals) ? signalData!.decimals : 2;
  const activeLot = lotBySymbol[selectedSymbol] ?? getLotSpec(selectedSymbol).minLot;
  const activeTradeUsd = usdBySymbol[selectedSymbol] ?? defaultUsd;
  const setActiveLot = useCallback(
    (nextLot: number) => {
      const clean = normalizeLot(selectedSymbol, nextLot, true);
      setLotBySymbol((prev) => ({ ...prev, [selectedSymbol]: clean }));
    },
    [selectedSymbol]
  );
  const setActiveTradeUsd = useCallback(
    (nextUsd: number) => {
      const clean = Math.max(1, Number(nextUsd.toFixed(2)));
      setUsdBySymbol((prev) => ({ ...prev, [selectedSymbol]: clean }));
    },
    [selectedSymbol]
  );

  // Live mark-to-market open trades on every incoming WebSocket tick + non-spam distress notification
  const liveOpenTrades = useMemo(() => {
    const base = state?.open_trades ?? [];
    return base.map((t) => {
      const tk = liveTicks[t.symbol];
      if (!tk || tk.price <= 0) return t;
      const lots = t.lot_size ?? t.quantity;
      const unitVal = usdPerPriceUnitPerLot(t.symbol, tk.price);
      const diff = t.direction === "BUY" ? tk.price - t.entry_price : t.entry_price - tk.price;
      const gross = diff * unitVal * lots;
      const netUnrealized = Number((gross - (t.fee_usd ?? 0)).toFixed(2));
      const roe = Number(((netUnrealized / Math.max(t.margin_used || 1, 0.05)) * 100).toFixed(2));
      const nextBest =
        t.direction === "BUY"
          ? Math.max(t.best_price ?? t.entry_price, tk.price)
          : Math.min(t.best_price ?? t.entry_price, tk.price);
      return {
        ...t,
        current_price: tk.price,
        unrealized_pnl: netUnrealized,
        roe_pct: roe,
        best_price: nextBest,
      };
    });
  }, [state?.open_trades, liveTicks]);

  useEffect(() => {
    for (const t of liveOpenTrades) {
      const liveDir =
        t.symbol === selectedSymbol
          ? signalData?.ai_insight?.bias ?? signalData?.overlays?.latest_trend ?? null
          : state?.instruments?.find((i) => i.symbol === t.symbol)?.trend_bias ?? null;
      const d = evaluateOpenPositionDistress({
        direction: t.direction,
        entryPrice: t.entry_price,
        currentPrice: t.current_price,
        stopLoss: t.stop_loss,
        initialStopLoss: t.initial_stop_loss,
        bestPrice: t.best_price,
        breakevenArmed: t.breakeven_armed,
        liveTrendOrSignalDir: liveDir,
        shockwaveActive: Boolean(t.symbol === selectedSymbol && signalData?.ai_insight?.shockwave_active),
        shockwaveDirection:
          t.symbol === selectedSymbol ? signalData?.ai_insight?.shockwave_direction ?? null : null,
        shockwaveNoteTr:
          t.symbol === selectedSymbol ? signalData?.ai_insight?.shockwave_note_tr : undefined,
      });
      if (d.primaryBadgeTr) {
        const alertKey = `${t.id}:${d.primaryBadgeTr}`;
        if (!distressAlertedRef.current.has(alertKey)) {
          distressAlertedRef.current.add(alertKey);
          flashToast(`${t.symbol}: ${d.primaryBadgeTr}`, "err");
        }
      }
    }
  }, [liveOpenTrades, selectedSymbol, signalData?.ai_insight?.bias, signalData?.overlays?.latest_trend, state?.instruments, flashToast]);

  const openTradesCount = liveOpenTrades.length;

  const openThumbTicket = (side: "BUY" | "SELL") => {
    const refPx = (side === "BUY" ? curAsk : curBid) ?? curPrice ?? 0;
    if (refPx > 0) {
      const nextLv = normalizeOrderLevelsForDirection(side, editableLevels, refPx, dec);
      setEditableLevels(nextLv);
    }
    setMobilePreferredSide(side);
    setMobileActionFocus("trade");
    setMobileActionOpen(true);
  };

  const openThumbAi = () => {
    if (!cfg.ai_support_enabled) {
      void handleUpdateConfig({ ai_support_enabled: true });
    }
    setMobileActionFocus("ai");
    setMobileActionOpen(true);
  };

  const testMarks =
    showTestMarkers && state?.latest_test?.test_markers?.[selectedSymbol]
      ? state.latest_test.test_markers[selectedSymbol]
      : [];

  const activeIndicatorCount = useMemo(
    () => (cfg.indicators_config || []).filter((i) => i.enabled).length,
    [cfg.indicators_config]
  );
  const activeIsQuarantined = Boolean(
    signalData?.is_quarantined ??
      state?.instruments?.find((i) => i.symbol === selectedSymbol)?.is_quarantined
  );

  const showMobileThumbBar = !isFoldableUnfolded || !foldableSplitOpen;
  const extState = state as
    | (PersonalStateResponse & {
        live_broker_connected?: boolean;
        live_balance_usd?: number;
        kill_switch_active?: boolean;
      })
    | null;
  const personalLiveConnected = Boolean(extState?.live_broker_connected);
  const personalLiveBalUsd = Number(extState?.live_balance_usd ?? 0);
  const personalKillSwitch = wsKillSwitch !== null ? wsKillSwitch : Boolean(extState?.kill_switch_active);

  return (
    <div
      data-testid="personal-cockpit-root"
      className={`h-dvh w-screen overflow-hidden flex flex-col bg-canvas text-ink select-none pt-[var(--qe-safe-top)] ${
        showMobileThumbBar ? "lg:pb-[var(--qe-safe-bottom)]" : "pb-[var(--qe-safe-bottom)]"
      }`}
    >
      {/* Balanced Top Command Bar (Single-Row in Foldable Magic V2 Mode) */}
      <PersonalTopBar
        config={cfg}
        allPairs={state?.all_pairs ?? []}
        selectedSymbol={selectedSymbol}
        timeframe={timeframe}
        curPrice={curPrice}
        curChg={curChg}
        spreadPips={isFiniteNum(signalData?.tick?.spread_pips) ? signalData!.tick.spread_pips : undefined}
        decimals={dec}
        activeIndicatorCount={activeIndicatorCount}
        feedStatus={activeTick?.status ?? signalData?.tick?.status}
        reopensAtTr={activeTick?.reopens_at_tr ?? signalData?.tick?.reopens_at_tr}
        isQuarantined={activeIsQuarantined}
        isFoldableUnfolded={isFoldableUnfolded}
        liveBrokerConnected={personalLiveConnected}
        liveBalanceUsd={personalLiveBalUsd}
        killSwitchActive={personalKillSwitch}
        onSelectSymbol={setSelectedSymbol}
        onSelectTimeframe={setTimeframe}
        onTogglePair={handleTogglePair}
        onToggleAiSupport={() => void handleUpdateConfig({ ai_support_enabled: !cfg.ai_support_enabled })}
        onToggleAutonomous={(auto) => void handleUpdateConfig({ autonomous_mode: auto })}
        onOpenParams={() => setParamModalOpen(true)}
        onOpenBuySellModal={() => setBuySellModalOpen(true)}
        onOpenDrawer={(t, sub) => {
          if (sub) setDrawerSubTab(sub);
          setDrawer(t);
        }}
        onToggleMobileWatchlist={() => setMobileWatchlistOpen(true)}
        onToggleMobileAction={() => setMobileActionOpen(true)}
        foldableSplitOpen={foldableSplitOpen}
        onToggleFoldableSplit={() => setFoldableSplitOpen((v) => !v)}
        showSubBar={view.subBar}
        showSubBarTimeframes={!view.chartToolbar}
        landscapePhone={isLandscapePhone}
      />

      {/* Modular Trading Cockpit (63%/37% 2-Pane Split on Foldable Magic V2; 3-Zone on Desktop; Chart-First on Phone) */}
      <main className="flex-1 flex min-h-0 min-w-0 overflow-hidden">
        {/* Zone 1: Left Mini Watchlist & Signal Rail (Desktop lg+ when not in Foldable 2-Pane) */}
        {!isFoldableUnfolded && (view.watchlist || mobileWatchlistOpen) && (
          <PersonalWatchlistRail
            instruments={state?.instruments ?? []}
            allPairs={state?.all_pairs ?? []}
            enabledPairs={cfg.enabled_pairs}
            selectedSymbol={selectedSymbol}
            liveTicks={liveTicks}
            collapsed={watchlistCollapsed}
            mobileOpen={mobileWatchlistOpen}
            timeframe={timeframe}
            onToggleCollapse={() => setWatchlistCollapsed((v) => !v)}
            onCloseMobile={() => setMobileWatchlistOpen(false)}
            onSelectSymbol={setSelectedSymbol}
            onTogglePair={(sym) => void handleTogglePair(sym)}
            onRemovePair={(sym) => void handleRemovePair(sym)}
            onReorderPairs={(next) => void handleReorderPairs(next, true)}
            hasCustomOrder={hasCustomPairOrder}
            onResetToVolumeOrder={(volOrder) => {
              setHasCustomPairOrder(false);
              try {
                window.localStorage.removeItem("qe:personal-custom-pair-order");
                window.localStorage.removeItem("qe:personal-custom-pair-list");
              } catch {
                // ignore
              }
              void handleReorderPairs(volOrder, false);
              flashToast("İzleme listesi Piyasa Büyüklüğü & Hacim sırasına sıfırlandı");
            }}
            onApplyAiLevelsFromScan={(lv) => {
              setLevelSyncMode("locked");
              setEditableLevels(lv);
            }}
          />
        )}

        {/* Zone 2: Center Candlestick Canvas + Collapsible Bottom Mini-Dock */}
        <div className="flex-1 flex flex-col min-w-0 min-h-0 overflow-hidden">
          <PersonalChart
            data={signalData}
            config={cfg}
            liveTick={activeTick ?? null}
            extraTestMarkers={testMarks}
            editableLevels={editableLevels}
            lotSize={activeLot}
            tradeAmountUsd={activeTradeUsd}
            balanceUsd={state?.paper_summary?.equity_usd ?? cfg.order_budget_usd ?? 100}
            usedMarginUsd={state?.paper_summary?.used_margin_usd ?? 0}
            mt5MarginLeverage={mt5MarginLeverage}
            ordering={ordering}
            workspaceScope="PERSONAL"
            view={view}
            liveBrokerConnected={personalLiveConnected}
            activeTimeframe={timeframe}
            onSelectTimeframe={(nextTf) => {
              setTimeframe(nextTf);
              void personalApi.updateConfig({ default_timeframe: nextTf }).catch(() => {});
            }}
            onLotChange={setActiveLot}
            onSelectSymbol={setSelectedSymbol}
            onTradeAmountUsdChange={setActiveTradeUsd}
            onLevelsChange={(lv) => {
              setLevelSyncMode("locked");
              setEditableLevels(lv);
            }}
            onFlashToast={flashToast}
            onQuickChartOrder={async (ord) => {
              setLevelSyncMode("locked");
              setEditableLevels({
                entry: ord.entryPrice,
                sl: ord.stopLoss,
                tp1: ord.tp1,
                tp2: ord.tp2,
              });
              await handleQuickOrder(ord.direction, {
                lot_size: ord.lotSize,
                budget_usd: ord.lotSize
                  ? (state?.paper_summary?.equity_usd ?? cfg.order_budget_usd ?? 100)
                  : ord.stakeUsd,
                risk_pct: ord.lotSize ? cfg.risk_pct || 1.0 : undefined,
                leverage: ord.leverage,
                mt5_margin_leverage: mt5MarginLeverage,
                entry_price: ord.entryPrice,
                stop_loss: ord.stopLoss,
                tp1: ord.tp1,
                tp2: ord.tp2,
                ai_instant: true,
              });
            }}
            onExecuteSide={(side, lotVal, usdVal) => {
              const refPx = (side === "BUY" ? curAsk : curBid) ?? curPrice ?? 0;
              const norm = normalizeOrderLevelsForDirection(
                side,
                editableLevels,
                refPx,
                dec,
                signalData?.overlays?.latest_atr
              );
              setEditableLevels(norm);
              const useLot = lotVal !== undefined && lotVal > 0;
              void handleQuickOrder(side, {
                lot_size: useLot ? lotVal : undefined,
                budget_usd: useLot
                  ? (state?.paper_summary?.equity_usd ?? cfg.order_budget_usd ?? 100)
                  : (usdVal ?? activeTradeUsd),
                risk_pct: useLot ? cfg.risk_pct || 1.0 : undefined,
                leverage: cfg.max_leverage || 3,
                mt5_margin_leverage: mt5MarginLeverage,
                entry_price: norm.entry,
                stop_loss: norm.sl,
                tp1: norm.tp1,
                tp2: norm.tp2,
              });
            }}
          />
          {!isFoldableUnfolded && view.bottomDock && (
            <PersonalBottomDock
              openTrades={liveOpenTrades}
              markers={signalData?.markers ?? []}
              activeSymbol={selectedSymbol}
              activeTimeframe={timeframe}
              liveTrendBySymbol={Object.fromEntries(
                (state?.instruments ?? []).map((i) => [i.symbol, i.trend_bias ?? null])
              )}
              onCloseTrade={(id) => void handleCloseTrade(id)}
              onBreakevenTrade={(id) => void handleBreakevenTrade(id)}
            />
          )}
        </div>

        {/* Zone 3: Honor Magic V2 4-Tab All-in-One Control Hub (when Unfolded) OR Standard Right Dock */}
        {isFoldableUnfolded ? (
          foldableSplitOpen ? (
            <PersonalFoldableHub
              symbol={selectedSymbol}
              config={cfg}
              signalData={signalData}
              instruments={state?.instruments ?? []}
              allPairs={state?.all_pairs ?? []}
              liveTicks={liveTicks}
              curPrice={curPrice}
              bid={curBid}
              ask={curAsk}
              lotSize={activeLot}
              tradeAmountUsd={activeTradeUsd}
              mt5MarginLeverage={mt5MarginLeverage}
              ordering={ordering}
              levels={editableLevels}
              levelSyncMode={levelSyncMode}
              paperSummary={state?.paper_summary}
              openTradesCount={openTradesCount}
              testRunning={testRunning}
              onLotChange={setActiveLot}
              onTradeAmountUsdChange={setActiveTradeUsd}
              onMt5MarginLeverageChange={setMt5MarginLeverage}
              onLevelsChange={setEditableLevels}
              onLevelSyncModeChange={setLevelSyncMode}
              onSelectSymbol={setSelectedSymbol}
              onTogglePair={(sym) => void handleTogglePair(sym)}
              onRemovePair={(sym) => void handleRemovePair(sym)}
              onReorderPairs={(next) => void handleReorderPairs(next)}
              onQuickOrder={(dir, opts) => handleQuickOrder(dir, opts)}
              onUpdateConfig={(patch) => void handleUpdateConfig(patch)}
              onResetPaper={(newBal) => void handleResetPaper(newBal)}
              onRunTest={() => void handleRunTest()}
              onOpenDrawer={(t, sub) => {
                if (sub) setDrawerSubTab(sub);
                setDrawer(t);
              }}
              onOpenBuySellModal={() => setBuySellModalOpen(true)}
            />
          ) : null
        ) : view.actionDock || mobileActionOpen ? (
          <PersonalActionDock
            symbol={selectedSymbol}
            signalData={signalData}
            config={cfg}
            curPrice={curPrice}
            bid={curBid}
            ask={curAsk}
            lotSize={activeLot}
            tradeAmountUsd={activeTradeUsd}
            mt5MarginLeverage={mt5MarginLeverage}
            paperSummary={state?.paper_summary}
            ordering={ordering}
            collapsed={actionCollapsed}
            mobileOpen={mobileActionOpen}
            foldableSplitOpen={false}
            mobileInitialFocus={mobileActionFocus}
            preferredSide={mobilePreferredSide}
            levels={editableLevels}
            levelSyncMode={levelSyncMode}
            liveOrderGuard={state?.live_order_guard ?? null}
            onLotChange={setActiveLot}
            onTradeAmountUsdChange={setActiveTradeUsd}
            onMt5MarginLeverageChange={setMt5MarginLeverage}
            onResetPaper={(newBal) => void handleResetPaper(newBal)}
            onLevelsChange={setEditableLevels}
            onLevelSyncModeChange={setLevelSyncMode}
            onToggleCollapse={() => setActionCollapsed((v) => !v)}
            onCloseMobile={() => setMobileActionOpen(false)}
            onConnectBroker={() => {
              setMobileActionOpen(false);
              setDrawerSubTab("accounts");
              setDrawer("trades");
            }}
            onQuickOrder={(dir, opts) => handleQuickOrder(dir, opts)}
            onUpdateConfig={(patch) => void handleUpdateConfig(patch)}
          />
        ) : null}
      </main>

      {/* Sticky 4-Action Mobile Thumb Bar (< lg when not in Foldable 2-Pane Split) */}
      {showMobileThumbBar && (
        <div
          data-testid="personal-mobile-thumb-bar"
          className="lg:hidden shrink-0 bg-[#0B0F17] border-t border-[#1E2636] px-2 pt-1.5 pb-[calc(6px+var(--qe-safe-bottom))] [@media(max-height:520px)]:pt-1 [@media(max-height:520px)]:pb-[calc(3px+var(--qe-safe-bottom))] grid grid-cols-4 gap-1.5 z-30 [&>button]:[@media(max-height:520px)]:h-8"
        >
          <button
            type="button"
            data-testid="personal-thumb-buy-btn"
            onClick={() => openThumbTicket("BUY")}
            className="h-11 rounded-xl bg-long/20 hover:bg-long/30 border border-long/60 text-long flex flex-col items-center justify-center leading-tight"
          >
            <span className="text-[11px] font-bold">
              🟢 BUY · {isLotMode ? formatLotLabel(selectedSymbol, activeLot) : formatUsdAmount(activeTradeUsd)}
            </span>
            <span className="text-[10px] font-mono tabular-nums text-ink">
              {isFiniteNum(curAsk) ? curAsk.toFixed(dec) : "—"}
            </span>
          </button>

          <button
            type="button"
            data-testid="personal-thumb-sell-btn"
            onClick={() => openThumbTicket("SELL")}
            className="h-11 rounded-xl bg-short/20 hover:bg-short/30 border border-short/60 text-short flex flex-col items-center justify-center leading-tight"
          >
            <span className="text-[11px] font-bold">
              🔴 SELL · {isLotMode ? formatLotLabel(selectedSymbol, activeLot) : formatUsdAmount(activeTradeUsd)}
            </span>
            <span className="text-[10px] font-mono tabular-nums text-ink">
              {isFiniteNum(curBid) ? curBid.toFixed(dec) : "—"}
            </span>
          </button>

          <button
            type="button"
            data-testid="personal-thumb-ai-btn"
            onClick={openThumbAi}
            className={`h-11 rounded-xl border flex flex-col items-center justify-center leading-tight ${
              cfg.ai_support_enabled
                ? "bg-indigo-500/20 border-indigo-400/60 text-indigo-200"
                : "bg-[#111824] border-[#243044] text-ink"
            }`}
          >
            <span className="text-[11px] font-semibold inline-flex items-center gap-1">
              <Brain className="w-3.5 h-3.5 text-emerald-400" />
              <span>AI</span>
            </span>
            <span className="text-[9px] text-muted">{cfg.ai_support_enabled ? "Aktif" : "Analiz Aç"}</span>
          </button>

          <button
            type="button"
            data-testid="personal-thumb-trades-btn"
            onClick={() => {
              setDrawerSubTab("positions");
              setDrawer("trades");
            }}
            className="h-11 rounded-xl bg-[#111824] border border-[#243044] text-ink flex flex-col items-center justify-center leading-tight"
          >
            <span className="text-[11px] font-semibold inline-flex items-center gap-1">
              <BarChart2 className="w-3.5 h-3.5 text-gold" />
              <span>İşlemler</span>
            </span>
            <span className="text-[10px] font-mono text-gold">({openTradesCount})</span>
          </button>
        </div>
      )}

      {/* Dedicated BUY / SELL Signal & AI Calibration Modal */}
      <PersonalBuySellModal
        open={buySellModalOpen}
        config={cfg}
        signalData={signalData}
        onClose={() => setBuySellModalOpen(false)}
        onUpdateConfig={(patch) => void handleUpdateConfig(patch)}
      />

      {/* Parameter & Custom Indicator Builder Modal */}
      <PersonalParameterModal
        open={paramModalOpen}
        config={cfg}
        onClose={() => setParamModalOpen(false)}
        onSave={handleUpdateConfig}
      />

      {/* Side Drawers: Strateji Testi / İşlemler & Borsa API / Ayarlar */}
      <PersonalDrawers
        tab={drawer}
        initialTradesSubTab={drawerSubTab}
        onClose={() => setDrawer("none")}
        state={state ? { ...state, open_trades: liveOpenTrades } : null}
        signalData={signalData}
        testRunning={testRunning}
        showTestMarkers={showTestMarkers}
        onToggleTestMarkers={() => setShowTestMarkers((v) => !v)}
        onRunTest={() => void handleRunTest()}
        onUpdateConfig={(patch) => void handleUpdateConfig(patch)}
        onCloseTrade={(id) => void handleCloseTrade(id)}
        onBreakevenTrade={(id) => void handleBreakevenTrade(id)}
        onResetPaper={(newBal) => void handleResetPaper(newBal)}
        onAccountsChanged={() => void refreshState()}
      />

      <RealBrokerRequiredPrompt
        open={Boolean(realBrokerPrompt)}
        workspaceLabel="Kişisel Alan"
        messageTr={realBrokerPrompt?.messageTr}
        draft={realBrokerPrompt?.draft ?? null}
        onClose={() => setRealBrokerPrompt(null)}
        onConnectBroker={() => {
          setMobileActionOpen(false);
          setDrawerSubTab("accounts");
          setDrawer("trades");
        }}
      />

      {toast && (
        <div
          className={`fixed top-[calc(var(--qe-safe-top)+52px)] inset-x-3 md:top-auto md:bottom-[calc(20px+var(--qe-safe-bottom))] md:right-5 md:left-auto z-[70] px-3.5 py-2 rounded-xl border text-xs font-medium shadow-xl ${
            toast.tone === "err"
              ? "bg-panel border-short text-short"
              : "bg-panel border-long text-long"
          }`}
        >
          {toast.msg}
        </div>
      )}
    </div>
  );
}
