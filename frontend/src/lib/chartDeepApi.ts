/** Typed API client & <5ms instant client-side quant preview for Deep History, Immutable Signals, Combo Scanner & Click-AI Trade. */

import { fetchWithSilentRetry, getApiBase } from "@/lib/api";
import { getLotSpec } from "@/lib/lots";

export type ChartHistoryRangeKey = "1G" | "1H" | "1A" | "3A";

export interface DeepHistoryCandle {
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume?: number;
  /** Display-only continuity bar (provider gap); never persisted / never used for signals or AI. */
  synthetic?: boolean;
}

export interface DeepMarketHistoryResponse {
  symbol: string;
  decimals: number;
  requested_timeframe: string;
  effective_timeframe: string;
  range_key: ChartHistoryRangeKey;
  days: number;
  window_start_ts: number;
  resolution_note_tr: string | null;
  source: string;
  bar_count: number;
  synthetic_bar_count?: number;
  real_bar_count?: number;
  candles: DeepHistoryCandle[];
}

export interface ImmutableSignalRecord {
  id: string;
  symbol: string;
  timeframe: string;
  mode: "PRO" | "PERSONAL";
  bar_ts: number;
  direction: "BUY" | "SELL";
  entry_price: number;
  sl_price: number;
  tp1_price: number;
  tp2_price: number;
  score: number;
  combo_label_tr: string;
  outcome: "OPEN" | "TP_HIT" | "SL_HIT";
  outcome_label_tr: string;
  realized_r: number;
  resolved_ts: number | null;
  /** Fired on a synthetic continuity bar: shown for context, NOT stored in the immutable ledger. */
  synthetic?: boolean;
  /** v12.0 NFI-X8 / MultiMa entry tag (e.g. `NFI_L1_DIP_RECLAIM`). */
  nfi_tag?: string;
  signal_engine?: string;
  /** Set when a `15m` signal is projected onto a `1m/5m/10m` chart. */
  projected_from_timeframe?: string;
  source_bar_ts?: number;
  badge_tr?: string;
}

export interface FormingCandidatePreview {
  status: "FORMING_WAIT_CLOSE";
  label_tr: string;
  direction: "BUY" | "SELL";
  bar_ts: number;
  timeframe: string;
  seconds_to_close: number;
  entry_price: number;
  sl_price: number;
  tp1_price: number;
  tp2_price: number;
  reason_tr: string;
  /** Closed-candle trend the candidate agrees with (counter-trend candidates are not shown) */
  bias?: "BUY" | "SELL" | "NEUTRAL";
  /** What the engine is waiting for */
  stage_tr?: string;
}

export interface ExpertMarketCommentary {
  verdict: "ONAYLI_AL" | "ONAYLI_SAT" | "PUSUDA_BEKLE" | string;
  badge_tr: string;
  reason_tr: string;
}

export interface SignalsHistoryResponse {
  warning?: string;
  /** NFI signals against the Supertrend 4h trend are hidden (crypto only) */
  trend_filter?: { engine: string; applied: boolean; hidden: number };
  symbol: string;
  requested_timeframe: string;
  effective_timeframe: string;
  signal_engine?: string;
  signal_source_timeframe?: string;
  projected_to_timeframe?: string | null;
  range_key: ChartHistoryRangeKey;
  mode: "PRO" | "PERSONAL";
  resolution_note_tr: string | null;
  scorecard: {
    range_key: string;
    total: number;
    wins: number;
    losses: number;
    open_count: number;
    win_rate_pct: number;
    synthetic_count?: number;
  };
  candidate_preview?: FormingCandidatePreview | null;
  expert_commentary?: ExpertMarketCommentary | null;
  signals: ImmutableSignalRecord[];
}

export interface ComboIndicatorProof {
  ok: boolean;
  text_tr: string;
}

export interface PersonalSynthesizedPairItem {
  symbol: string;
  display_name: string;
  asset_class: string;
  decimals: number;
  price: number;
  market_open: boolean;
  feed_status: string;
  status_badge_tr: string;
  reopens_at_tr: string;
  signal_action: "BUY" | "SELL" | "PUSU";
  direction_hint: "BUY" | "SELL";
  score_pct: number;
  combo_id: string;
  combo_label_tr: string;
  indicator_proofs: ComboIndicatorProof[];
  win_rate_30d: number;
  profit_factor_30d: number;
  trades_30d: number;
  rr_ratio: number;
  ai_levels: {
    entry: number;
    sl: number;
    tp1: number;
    tp2: number;
  };
}

export interface PersonalSynthesizeScanResponse {
  timeframe: string;
  selected_roles: {
    trend_backbone: string[];
    entry_momentum: string[];
    strength_filters: string[];
  };
  tested_combinations_count: number;
  pairs_count: number;
  items: PersonalSynthesizedPairItem[];
}

export interface ClickedSideLevels {
  direction: "BUY" | "SELL";
  entry_price: number;
  sl_price: number;
  tp1_price: number;
  tp2_price: number;
  tp1_rr: number;
  net_rr: number;
  order_mechanic: "MARKET" | "BUY_LIMIT" | "BUY_STOP" | "SELL_LIMIT" | "SELL_STOP";
  order_mechanic_tr: string;
  risk_usd: number;
  tp1_profit_usd: number;
  tp2_profit_usd: number;
}

export interface ClickedChartAiLevelsResponse {
  symbol: string;
  decimals: number;
  timeframe: string;
  clicked_entry_price: number;
  live_price: number;
  live_bid: number;
  live_ask: number;
  atr: number;
  ai_recommended_direction: "BUY" | "SELL";
  ai_confidence_pct: number;
  alignment_score_pct?: number;
  is_counter_trend?: boolean;
  active: ClickedSideLevels;
  sides: {
    BUY: ClickedSideLevels;
    SELL: ClickedSideLevels;
  };
  rationale_tr: string;
}

function calcCausalEmaClient(values: number[], period: number): number {
  if (values.length === 0) return 0;
  const k = 2 / (Math.max(1, period) + 1);
  let ema = values[0];
  for (let i = 1; i < values.length; i++) {
    const v = Number.isFinite(values[i]) ? values[i] : ema;
    ema = v * k + ema * (1 - k);
  }
  return ema;
}

/**
 * < 2ms instant client-side closed-candle structural AI level builder so single-click on chart draws
 * crisp draft lines immediately without waiting for network RTT, before async server refinement.
 */
export function buildInstantClickedAiLevels(params: {
  symbol: string;
  decimals: number;
  timeframe: string;
  clickedEntryPrice: number;
  livePrice: number;
  liveBid?: number;
  liveAsk?: number;
  atrHint?: number;
  aiBiasHint?: "BUY" | "SELL" | "NEUTRAL" | null;
  preferredDirection?: "BUY" | "SELL" | null;
  stakeUsd?: number;
  leverage?: number;
  candles?: { time: number; open: number; high: number; low: number; close: number; volume?: number }[];
}): ClickedChartAiLevelsResponse {
  const {
    symbol,
    decimals,
    timeframe,
    clickedEntryPrice,
    livePrice,
    liveBid,
    liveAsk,
    atrHint,
    aiBiasHint,
    preferredDirection,
    stakeUsd = 25,
    leverage = 3,
    candles = [],
  } = params;
  const spec = getLotSpec(symbol);
  const pip = Math.pow(10, -Math.min(decimals, 5));
  const entry = Number(Math.max(pip, clickedEntryPrice).toFixed(decimals));
  const mid = livePrice > 0 ? livePrice : entry;
  const bid = liveBid && liveBid > 0 ? liveBid : Number((mid - pip * 2).toFixed(decimals));
  const ask = liveAsk && liveAsk > 0 ? liveAsk : Number((mid + pip * 2).toFixed(decimals));

  // Slice closed candles (`candles.slice(0, -1)` when `>= 6` bars) so live forming ticks never flip direction!
  const closedSeries = candles.length >= 6 ? candles.slice(0, -1) : candles;
  let atr = Math.max(atrHint && atrHint > 0 ? atrHint : entry * 0.0022, pip * 6, entry * 0.0008);
  let recDir: "BUY" | "SELL" = aiBiasHint === "SELL" ? "SELL" : "BUY";
  let baseAlignment = 64.0;
  let recentLow8 = entry - atr * 1.25;
  let recentHigh8 = entry + atr * 1.25;
  let swingLow20 = entry - atr * 2.45;
  let swingHigh20 = entry + atr * 2.45;
  let netBodyAtr = 0;

  if (closedSeries.length >= 5) {
    const closes = closedSeries.map((c) => (Number.isFinite(c.close) ? c.close : mid));
    const opens = closedSeries.map((c) => (Number.isFinite(c.open) ? c.open : mid));
    const highs = closedSeries.map((c) => (Number.isFinite(c.high) ? c.high : mid));
    const lows = closedSeries.map((c) => (Number.isFinite(c.low) ? c.low : mid));
    const vols = closedSeries.map((c) => (Number.isFinite(c.volume) && (c.volume ?? 0) > 0 ? Number(c.volume) : 1));

    // Causal ATR(14) if atrHint missing
    if (!atrHint || atrHint <= 0) {
      let trSum = 0;
      const nAtr = Math.min(14, closes.length - 1);
      for (let i = closes.length - nAtr; i < closes.length; i++) {
        const hl = highs[i] - lows[i];
        const hc = Math.abs(highs[i] - closes[i - 1]);
        const lc = Math.abs(lows[i] - closes[i - 1]);
        trSum += Math.max(hl, hc, lc, pip);
      }
      if (nAtr > 0) {
        atr = Math.max(trSum / nAtr, pip * 6, entry * 0.0008);
      }
    }

    const ema21 = calcCausalEmaClient(closes, 21);
    const ema50 = calcCausalEmaClient(closes, 50);
    const lastClose = closes[closes.length - 1];
    const lastOpen = opens[opens.length - 1];
    const lastHigh = highs[highs.length - 1];
    const lastLow = lows[lows.length - 1];

    const wVwap = Math.min(24, closes.length);
    let pvSum = 0;
    let vSum = 0;
    for (let i = closes.length - wVwap; i < closes.length; i++) {
      const tp = (highs[i] + lows[i] + closes[i]) / 3;
      pvSum += tp * vols[i];
      vSum += vols[i];
    }
    const vwap = vSum > 0 ? pvSum / vSum : lastClose;

    const k4 = Math.min(4, closes.length);
    let bodySum = 0;
    let greenCnt = 0;
    let redCnt = 0;
    for (let i = closes.length - k4; i < closes.length; i++) {
      const b = closes[i] - opens[i];
      bodySum += b;
      if (b > 0) greenCnt++;
      else if (b < 0) redCnt++;
    }
    netBodyAtr = bodySum / Math.max(atr, 1e-9);
    const netChange4Atr = (lastClose - closes[closes.length - k4]) / Math.max(atr, 1e-9);

    recentLow8 = Math.min(...lows.slice(-Math.min(8, lows.length)));
    recentHigh8 = Math.max(...highs.slice(-Math.min(8, highs.length)));
    swingLow20 = Math.min(...lows.slice(-Math.min(20, lows.length)));
    swingHigh20 = Math.max(...highs.slice(-Math.min(20, highs.length)));

    const rngLast = Math.max(lastHigh - lastLow, 1e-9);
    const upperWickRatio = (lastHigh - Math.max(lastOpen, lastClose)) / rngLast;
    const lowerWickRatio = (Math.min(lastOpen, lastClose) - lastLow) / rngLast;

    let bullEdge = 0;
    bullEdge += lastClose >= ema21 ? 18 : -18;
    bullEdge += ema21 >= ema50 ? 11 : -11;
    bullEdge += lastClose >= vwap ? 8 : -8;
    bullEdge += Math.max(-24, Math.min(24, netBodyAtr * 11.5 + netChange4Atr * 4.5));
    if (greenCnt >= 3 && netBodyAtr > 0.15) bullEdge += 9;
    else if (redCnt >= 3 && netBodyAtr < -0.15) bullEdge -= 9;

    if (lastHigh >= swingHigh20 * 0.9992 && upperWickRatio >= 0.55 && lastClose < lastOpen) {
      bullEdge -= 14;
    } else if (lastLow <= swingLow20 * 1.0008 && lowerWickRatio >= 0.55 && lastClose > lastOpen) {
      bullEdge += 14;
    }

    const bullScore = Math.max(9, Math.min(93, 50 + bullEdge * 0.62));
    recDir = bullScore >= 50 ? "BUY" : "SELL";
    baseAlignment = Math.max(52, Math.min(90, 53.5 + Math.abs(bullScore - 50) * 0.86));
  }

  const spreadCost = Math.max(Math.abs(ask - bid), pip * 2);

  const makeSide = (side: "BUY" | "SELL"): ClickedSideLevels => {
    const minSl = Math.max(atr * 0.95, spreadCost * 3, pip * 5, entry * 0.0008);
    const maxSl = Math.max(minSl * 1.35, atr * 2.35);
    const rawStructSl = side === "BUY" ? recentLow8 - 0.28 * atr : recentHigh8 + 0.28 * atr;
    const rawSlDist =
      side === "BUY"
        ? rawStructSl < entry
          ? entry - rawStructSl
          : atr * 1.35
        : rawStructSl > entry
          ? rawStructSl - entry
          : atr * 1.35;
    const slDist = Math.max(minSl, Math.min(maxSl, rawSlDist));

    const sl =
      side === "BUY"
        ? Number(Math.max(pip, entry - slDist).toFixed(decimals))
        : Number((entry + slDist).toFixed(decimals));
    const effSpan = Math.max(Math.abs(entry - sl), pip * 2);

    const structRoom = side === "BUY" ? Math.max(0, swingHigh20 - entry) : Math.max(0, entry - swingLow20);
    const tp1Dist = Math.max(
      effSpan * 1.65,
      structRoom > 0 ? Math.min(effSpan * 2.25, structRoom * 0.65) : 0,
      spreadCost * 4.5
    );
    const tp2Dist = Math.max(effSpan * 2.55, tp1Dist * 1.48, Math.min(effSpan * 3.85, structRoom + 0.45 * atr));

    const tp1 =
      side === "BUY"
        ? Number((entry + tp1Dist).toFixed(decimals))
        : Number(Math.max(pip, entry - tp1Dist).toFixed(decimals));
    const tp2 =
      side === "BUY"
        ? Number(Math.max(tp1 + pip * 2, entry + tp2Dist).toFixed(decimals))
        : Number(Math.max(pip, Math.min(tp1 - pip * 2, entry - tp2Dist)).toFixed(decimals));

    const tp1Rr = Number(Math.max(1.15, (Math.abs(tp1 - entry) - spreadCost) / effSpan).toFixed(2));
    const netRr = Number(Math.max(1.4, (Math.abs(tp2 - entry) - spreadCost) / effSpan).toFixed(2));

    const tol = Math.max(Math.abs(ask - bid) * 1.5, atr * 0.08, pip * 2);
    let mech: ClickedSideLevels["order_mechanic"] = "MARKET";
    let mechTr = "⚡ Anlık Piyasa Emri";
    if (side === "BUY") {
      if (Math.abs(entry - ask) <= tol) {
        mech = "MARKET";
        mechTr = "⚡ Anlık Piyasa Emri";
      } else if (entry < ask) {
        mech = "BUY_LIMIT";
        mechTr = "🎯 Alış Limit (İndirimli Geri Çekilme)";
      } else {
        mech = "BUY_STOP";
        mechTr = "🚀 Alış Stop (Yukarı Kırılım)";
      }
    } else {
      if (Math.abs(entry - bid) <= tol) {
        mech = "MARKET";
        mechTr = "⚡ Anlık Piyasa Emri";
      } else if (entry > bid) {
        mech = "SELL_LIMIT";
        mechTr = "🎯 Satış Limit (Dirençten Tepki)";
      } else {
        mech = "SELL_STOP";
        mechTr = "🚀 Satış Stop (Aşağı Kırılım)";
      }
    }

    const cfdScale = spec.assetClass === "CRYPTO" ? 1 : spec.assetClass === "FOREX" ? 10 : 6;
    const notional = Math.max(1, stakeUsd) * Math.max(1, leverage) * cfdScale;
    const riskUsd = Number(Math.min(stakeUsd * 0.95, notional * (effSpan / Math.max(entry, 1e-9))).toFixed(2));
    return {
      direction: side,
      entry_price: entry,
      sl_price: sl,
      tp1_price: tp1,
      tp2_price: tp2,
      tp1_rr: tp1Rr,
      net_rr: netRr,
      order_mechanic: mech,
      order_mechanic_tr: mechTr,
      risk_usd: riskUsd,
      tp1_profit_usd: Number((riskUsd * tp1Rr).toFixed(2)),
      tp2_profit_usd: Number((riskUsd * netRr).toFixed(2)),
    };
  };

  const buySide = makeSide("BUY");
  const sellSide = makeSide("SELL");
  const activeDir = preferredDirection ?? recDir;
  const isCounterTrend = activeDir !== recDir;
  const alignmentScore = Number((isCounterTrend ? Math.max(22, 100 - baseAlignment) : baseAlignment).toFixed(1));
  const activePlan = activeDir === "BUY" ? buySide : sellSide;
  const structLabel =
    recDir === "BUY"
      ? `Kapalı mum yapısı AL yönünde (4-mum ivmesi ${netBodyAtr >= 0 ? "+" : ""}${netBodyAtr.toFixed(2)} ATR)`
      : `Kapalı mum yapısı SAT yönünde (4-mum ivmesi ${netBodyAtr >= 0 ? "+" : ""}${netBodyAtr.toFixed(2)} ATR)`;

  return {
    symbol,
    decimals,
    timeframe,
    clicked_entry_price: entry,
    live_price: mid,
    live_bid: bid,
    live_ask: ask,
    atr: Number(atr.toFixed(decimals)),
    ai_recommended_direction: recDir,
    ai_confidence_pct: alignmentScore,
    alignment_score_pct: alignmentScore,
    is_counter_trend: isCounterTrend,
    active: activePlan,
    sides: { BUY: buySide, SELL: sellSide },
    rationale_tr: `${isCounterTrend ? "⚠️ Trend Tersi Seçim — " : ""}${structLabel} · R:R 1:${activePlan.net_rr} · AI Uyum %${Math.round(alignmentScore)}`,
  };
}

async function reqJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetchWithSilentRetry(`${getApiBase()}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    cache: "no-store",
  });
  if (!res.ok) {
    const body = (await res.json().catch(() => ({}))) as Record<string, unknown>;
    throw new Error((typeof body.detail === "string" && body.detail) || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

const _marketHistoryLru = new Map<string, { ts: number; data: DeepMarketHistoryResponse }>();
const _marketHistoryInflight = new Map<string, Promise<DeepMarketHistoryResponse>>();
const MAX_MARKET_HISTORY_LRU = 32;

export function peekCachedMarketHistory(
  symbol: string | undefined,
  timeframe: string,
  range: ChartHistoryRangeKey,
): DeepMarketHistoryResponse | null {
  if (!symbol || range === "1G") return null;
  return _marketHistoryLru.get(`${symbol}|${timeframe}|${range}`)?.data ?? null;
}

export const chartDeepApi = {
  getMarketHistory: (symbol: string, timeframe: string, range: ChartHistoryRangeKey): Promise<DeepMarketHistoryResponse> => {
    const key = `${symbol}|${timeframe}|${range}`;
    const hit = _marketHistoryLru.get(key);
    if (hit && Date.now() - hit.ts <= 25_000) {
      return Promise.resolve(hit.data);
    }
    let p = _marketHistoryInflight.get(key);
    if (!p) {
      p = reqJson<DeepMarketHistoryResponse>(
        `/api/market/history?symbol=${encodeURIComponent(symbol)}&timeframe=${encodeURIComponent(timeframe)}&range=${encodeURIComponent(range)}`
      )
        .then((res) => {
          if (_marketHistoryLru.has(key)) {
            _marketHistoryLru.delete(key);
          } else if (_marketHistoryLru.size >= MAX_MARKET_HISTORY_LRU) {
            const oldest = _marketHistoryLru.keys().next().value;
            if (oldest !== undefined) _marketHistoryLru.delete(oldest);
          }
          _marketHistoryLru.set(key, { ts: Date.now(), data: res });
          return res;
        })
        .finally(() => {
          _marketHistoryInflight.delete(key);
        });
      _marketHistoryInflight.set(key, p);
    }
    return p;
  },

  getSignalsHistory: (
    symbol: string,
    timeframe: string,
    range: ChartHistoryRangeKey,
    mode: "PRO" | "PERSONAL"
  ) =>
    reqJson<SignalsHistoryResponse>(
      `/api/signals/history?symbol=${encodeURIComponent(symbol)}&timeframe=${encodeURIComponent(timeframe)}&range=${encodeURIComponent(range)}&mode=${mode}`
    ),

  /** Supertrend 4h signals (the autonomous test trader's engine) with finished trades' results */
  getSupertrendSignals: (symbol: string, range: "1A" | "3A" | "6A" = "3A") =>
    reqJson<SupertrendSignalsResponse>(
      `/api/signals/supertrend?symbol=${encodeURIComponent(symbol)}&range=${range}`
    ),

  /** NFI candidates the guards blocked in the chart window, with what happened afterwards (display only) */
  getEliminatedSignals: (symbol: string, timeframe: string, range: ChartHistoryRangeKey) =>
    reqJson<EliminatedSignalsResponse>(
      `/api/signals/eliminated?symbol=${encodeURIComponent(symbol)}&timeframe=${encodeURIComponent(timeframe)}&range=${encodeURIComponent(range)}`
    ),

  /** Extra signal engines that passed tools/engine_search.py (each can be switched on / off on the chart) */
  getSignalEngines: (symbol?: string) =>
    reqJson<SignalEnginesResponse>(`/api/signals/engines${symbol ? `?symbol=${encodeURIComponent(symbol)}` : ""}`),

  /** One extra engine's historical signals with each finished trade's result (display only) */
  /** Every engine on `symbol` in one call; each signal lists the other engines that confirmed it */
  getAllEngineSignals: (symbol: string) =>
    reqJson<AllEngineSignalsResponse>(`/api/signals/engines/all?symbol=${encodeURIComponent(symbol)}&desk=true`),

  getEngineSignals: (symbol: string, engine: string) =>
    reqJson<EngineSignalsResponse>(`/api/signals/engine?symbol=${encodeURIComponent(symbol)}&engine=${encodeURIComponent(engine)}`),

  /** AI Strategy Evolution Center: audit (historical + untouched holdout), paper results, risk gate, live-money state */
  getEvolutionReport: () => reqJson<EvolutionReport>("/api/evolution/report"),

  /** Fable decision layer: status and the forward ledger of HARMAN candidates with Fable's verdicts */
  getFableReport: () => reqJson<FableReport>("/api/signals/fable"),

  /** One real Fable request with a test context (connection check, not a trade) */
  pingFable: () =>
    reqJson<{ ok: boolean; detail_tr?: string | null; verdict?: { reason_tr?: string; latency_s?: number } }>("/api/signals/fable/ping", { method: "POST" }),

  /** Shadow meta-label engine report (records every candidate, never trades) */
  getMetaShadowReport: (symbol?: string) =>
    reqJson<MetaShadowReport>(`/api/signals/meta-shadow${symbol ? `?symbol=${encodeURIComponent(symbol)}` : ""}`),

  synthesizePersonalScan: (timeframe: string = "15m") =>
    reqJson<PersonalSynthesizeScanResponse>("/api/personal/synthesize-scan", {
      method: "POST",
      body: JSON.stringify({ timeframe }),
    }),

  fetchClickedAiLevels: (body: {
    symbol: string;
    timeframe: string;
    clicked_entry_price: number;
    preferred_direction?: "BUY" | "SELL" | null;
    stake_usd?: number;
    leverage?: number;
  }) =>
    reqJson<ClickedChartAiLevelsResponse>("/api/personal/ai-levels", {
      method: "POST",
      body: JSON.stringify(body),
    }),
};

export interface SupertrendSignal {
  engine: "SUPERTREND_4H";
  direction: "BUY" | "SELL";
  signal_bar_ts: number;
  /** Open time of the 4h bar the trade enters on */
  entry_ts: number;
  entry_price: number;
  stop_loss: number;
  tp1: number;
  outcome: "OPEN" | "WIN" | "LOSS";
  net_r: number | null;
  /** Why it fired: Supertrend flip direction + 200-EMA side (engine's own rule values) */
  reason_tr?: string;
}

export interface EngineYearStats {
  n: number;
  win: number;
  pf: number;
  net_r: number;
}

export interface SignalEngineMeta {
  id: string;
  name_tr: string;
  /** Short badge prefix, e.g. "SRSI" */
  label: string;
  /** Badge rim colour */
  color: string;
  family: string;
  timeframe: string;
  side: string;
  exit: string;
  exit_tr: string;
  gold_ok: boolean;
  params?: Record<string, string | number>;
  source?: string;
  evidence: { y2024?: EngineYearStats; y2025?: EngineYearStats; y2026?: EngineYearStats; pairs_profitable?: number };
}

export interface SignalEnginesResponse {
  /** "CRYPTO" or "GOLD" (gold has its own researched engine set) */
  market?: string;
  engines: SignalEngineMeta[];
  rule_tr?: string;
  generated_at?: string;
}

export interface EngineSignal {
  engine: string;
  direction: "BUY" | "SELL";
  signal_bar_ts: number;
  entry_ts: number;
  entry_price: number;
  stop_loss: number;
  target: number | null;
  outcome: "OPEN" | "WIN" | "LOSS";
  net_r: number | null;
  reason_tr: string;
  /** Other engines (incl. "ST4H") that gave the same direction on this pair in the window before it */
  confirmed_by?: string[];
}

export interface BlendSignal extends EngineSignal {
  /** Weighted vote when it fired (threshold = BlendPack.threshold) */
  score: number;
  voters: { engine: string; same_side: boolean }[];
}

export interface BlendYearStats {
  n: number;
  per_day: number;
  win: number;
  pf: number;
  net_r: number;
  dd: number;
}

export interface BlendPack {
  enabled: boolean;
  note_tr?: string;
  design?: string;
  threshold?: number;
  window_h?: number;
  signals?: BlendSignal[];
  stats?: { count: number; open: number; win_rate_pct: number | null; net_r: number; pf: number | null };
  evidence?: Record<string, BlendYearStats>;
}

export interface AllEngineSignalsResponse {
  symbol: string;
  consensus_window_h: number | null;
  engines: EngineSignalsResponse[];
  blend?: BlendPack;
}

export interface EngineSignalsResponse {
  symbol: string;
  engine: string;
  timeframe?: string;
  supported: boolean;
  signals: EngineSignal[];
  stats?: { count: number; open: number; win_rate_pct: number | null; net_r: number; pf: number | null };
  meta?: SignalEngineMeta;
  note_tr?: string;
}

export interface SupertrendSignalsResponse {
  symbol: string;
  engine: "SUPERTREND_4H";
  timeframe: "4h";
  supported: boolean;
  signals: SupertrendSignal[];
  stats?: { count: number; win_rate_pct: number | null; net_r: number };
  note_tr?: string;
}

export interface EliminatedSignal {
  bar_ts: number;
  direction: "BUY" | "SELL";
  tag: string;
  guards: string[];
  guards_tr: string[];
  eliminated: boolean;
  outcome: "WIN" | "LOSS" | "OPEN";
  net_r: number | null;
  meta_prob: number | null;
  meta_take: boolean | null;
}

export interface EliminatedSignalsResponse {
  symbol: string;
  timeframe: string;
  eliminated: EliminatedSignal[];
  stats?: { count: number; resolved: number; would_have_won: number; net_r_if_taken: number };
  warning?: string;
}

export interface ShadowStats {
  count: number;
  win_rate_pct?: number;
  avg_r?: number;
  net_r?: number;
  pf?: number | null;
}

export interface MetaShadowReport {
  since: string | null;
  recorded: number;
  resolved: number;
  open: number;
  current_system: ShadowStats;
  shadow_model_would_take: ShadowStats;
  eliminated_all: ShadowStats;
  by_probability: (ShadowStats & { range: string })[];
  eliminated_by_guard: Record<string, Record<string, ShadowStats>>;
  model: { version?: string; threshold?: number; trained_at?: string; training?: Record<string, unknown> };
}

export interface FableStats {
  count: number;
  win_rate_pct?: number;
  net_r?: number;
  pf?: number | null;
}

export interface FableDecision {
  created_at: string;
  symbol: string;
  direction: "BUY" | "SELL";
  trigger_engine: string | null;
  blend_score: number | null;
  mode: string;
  source: "FABLE" | "FALLBACK";
  decision: "TAKE" | "SKIP";
  confidence: number | null;
  size_multiplier: number | null;
  reason_tr: string | null;
  executed: number;
  outcome: "WIN" | "LOSS" | null;
  net_r: number | null;
  latency_s: number | null;
}

export interface FableReport {
  model: string;
  effort: string;
  api_key_present: boolean;
  mode: "DECIDE" | "SHADOW" | "OFF" | null;
  last_status?: { ok: boolean | null; at: string | null; detail_tr: string | null };
  candidates: number;
  fable_answers: number;
  fallbacks: number;
  resolved: number;
  harman_all: FableStats;
  fable_take: FableStats;
  fable_skip: FableStats;
  fable_sized_r: number;
  tokens: { input: number; output: number };
  recent: FableDecision[];
}

export interface EvoPeriod {
  n: number;
  per_day: number;
  win?: number;
  pf?: number;
  net_r?: number;
  exp_r?: number;
  max_dd?: number;
  sharpe?: number;
}

export type EvoTable = Record<string, EvoPeriod> & { holdout: EvoPeriod; recent: EvoPeriod };

export interface EvolutionReport {
  champion: { name: string; engines: number; design: string | null; registry_generated_at: string | null; extra_pairs: number };
  historical_and_holdout: {
    generated_at?: string;
    n_trials?: number;
    core?: Record<string, EvoTable>;
    extra?: Record<string, EvoTable>;
    stats?: {
      dsr?: { dsr: number; sr: number; sr0: number };
      exp_r_ci_holdout?: [number, number] | null;
      exp_r_ci_recent?: [number, number] | null;
      mc_dd_holdout?: { p50: number; p95: number; p99: number; actual: number } | null;
      pbo_designs?: { pbo: number; combinations: number };
      cost_stress?: Record<string, EvoPeriod>;
    };
    decisions?: Record<string, unknown>;
    decision?: {
      verdict: string;
      date: string;
      integrated_tr: string[];
      rejected_tr: string[];
      insufficient_tr: string[];
      champion_before: string;
      champion_after: string;
    };
  };
  paper: {
    harman: { count: number; win_rate_pct: number | null; net_usd: number; pf: number | null; net_r: number | null };
    supertrend: { count: number; win_rate_pct: number | null; net_usd: number; pf: number | null; net_r: number | null };
    open_positions: number;
    engine_setting: string;
    running: boolean;
  };
  risk: {
    suspended: boolean;
    daily_realised_usd: number;
    daily_limit_usd: number;
    drawdown_usd: number;
    drawdown_limit_usd: number;
    open_long_crypto: number;
    open_short_crypto: number;
    max_same_side_crypto: number;
  };
  fable: { mode: string | null; api_key_present: boolean };
  live_money: { enabled: boolean };
  /** NFI weighted-confluence challenger, measured forward on the shadow ledger (never trades) */
  nfi_challenger?: {
    rule_tr?: string;
    challenger?: { count: number; win_rate_pct?: number; net_r?: number; pf?: number | null };
    extra_only?: { count: number; win_rate_pct?: number; net_r?: number; pf?: number | null };
    min_extra?: number;
    min_days?: number;
    days?: number;
    evidence_tr?: string;
    current?: { count: number; win_rate_pct?: number; net_r?: number; pf?: number | null };
    verdict?: "MEASURING" | "PROMOTE" | "REJECT";
  };
}
