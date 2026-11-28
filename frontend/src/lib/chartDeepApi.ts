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
}

export interface ExpertMarketCommentary {
  verdict: "ONAYLI_AL" | "ONAYLI_SAT" | "PUSUDA_BEKLE" | string;
  badge_tr: string;
  reason_tr: string;
}

export interface SignalsHistoryResponse {
  symbol: string;
  requested_timeframe: string;
  effective_timeframe: string;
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
  active: ClickedSideLevels;
  sides: {
    BUY: ClickedSideLevels;
    SELL: ClickedSideLevels;
  };
  rationale_tr: string;
}

/**
 * < 2ms instant client-side structural AI level builder so single-click on chart draws
 * crisp lines immediately without waiting for network RTT, before async server refinement.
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
  } = params;
  const spec = getLotSpec(symbol);
  const pip = Math.pow(10, -Math.min(decimals, 5));
  const entry = Number(Math.max(pip, clickedEntryPrice).toFixed(decimals));
  const mid = livePrice > 0 ? livePrice : entry;
  const bid = liveBid && liveBid > 0 ? liveBid : Number((mid - pip * 2).toFixed(decimals));
  const ask = liveAsk && liveAsk > 0 ? liveAsk : Number((mid + pip * 2).toFixed(decimals));
  const atr = Math.max(atrHint && atrHint > 0 ? atrHint : entry * 0.0022, pip * 6, entry * 0.0008);

  const recDir: "BUY" | "SELL" =
    aiBiasHint === "SELL" ? "SELL" : aiBiasHint === "BUY" ? "BUY" : entry <= mid ? "BUY" : "SELL";

  const makeSide = (side: "BUY" | "SELL"): ClickedSideLevels => {
    const slDist = Math.max(atr * 1.35, pip * 5, entry * 0.0008);
    const sl =
      side === "BUY"
        ? Number(Math.max(pip, entry - slDist).toFixed(decimals))
        : Number((entry + slDist).toFixed(decimals));
    const effSpan = Math.max(Math.abs(entry - sl), pip * 2);
    const tp1 =
      side === "BUY"
        ? Number((entry + effSpan * 1.68).toFixed(decimals))
        : Number(Math.max(pip, entry - effSpan * 1.68).toFixed(decimals));
    const tp2 =
      side === "BUY"
        ? Number((entry + effSpan * 2.65).toFixed(decimals))
        : Number(Math.max(pip, entry - effSpan * 2.65).toFixed(decimals));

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
      tp1_rr: 1.68,
      net_rr: 2.65,
      order_mechanic: mech,
      order_mechanic_tr: mechTr,
      risk_usd: riskUsd,
      tp1_profit_usd: Number((riskUsd * 1.68).toFixed(2)),
      tp2_profit_usd: Number((riskUsd * 2.65).toFixed(2)),
    };
  };

  const buySide = makeSide("BUY");
  const sellSide = makeSide("SELL");
  const activeDir = preferredDirection ?? recDir;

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
    ai_confidence_pct: 68,
    active: activeDir === "BUY" ? buySide : sellSide,
    sides: { BUY: buySide, SELL: sellSide },
    rationale_tr: `Tıklanan fiyat (${entry}) çevresinde yapısal ATR tabanlı AI TP/SL hazırlandı.`,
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

export const chartDeepApi = {
  getMarketHistory: (symbol: string, timeframe: string, range: ChartHistoryRangeKey) =>
    reqJson<DeepMarketHistoryResponse>(
      `/api/market/history?symbol=${encodeURIComponent(symbol)}&timeframe=${encodeURIComponent(timeframe)}&range=${encodeURIComponent(range)}`
    ),

  getSignalsHistory: (
    symbol: string,
    timeframe: string,
    range: ChartHistoryRangeKey,
    mode: "PRO" | "PERSONAL"
  ) =>
    reqJson<SignalsHistoryResponse>(
      `/api/signals/history?symbol=${encodeURIComponent(symbol)}&timeframe=${encodeURIComponent(timeframe)}&range=${encodeURIComponent(range)}&mode=${mode}`
    ),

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
