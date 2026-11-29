"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import {
  Award,
  CandlestickChart,
  Download,
  Eye,
  FileSpreadsheet,
  Globe,
  Pin,
  RefreshCw,
  Search,
  ShieldAlert,
  TrendingUp,
} from "lucide-react";
import { saveSharedPairContext } from "@/components/WorkspaceSwitcher";
import {
  getCachedPoolOverview,
  poolApi,
  type PoolBlindTradeItem,
  type PoolOverviewResponse,
  type PoolPairEvaluationItem,
} from "@/lib/poolApi";
import { useEngineVersion } from "@/lib/version";
import { useTerminalStore } from "@/store/useTerminalStore";

type PoolFilterKey =
  | "ALL_80"
  | "CHAMPIONS"
  | "CRYPTO_50"
  | "COMMODITIES_10"
  | "FOREX_10"
  | "INDICES_EQUITIES_10";

const GROUP_FILTERS: { id: PoolFilterKey; label: string }[] = [
  { id: "ALL_80", label: "🌐 Tümü (80)" },
  { id: "CHAMPIONS", label: "⭐ Sadece Şampiyonlar" },
  { id: "CRYPTO_50", label: "₿ Top 50 Kripto" },
  { id: "COMMODITIES_10", label: "🥇 Emtia (10)" },
  { id: "FOREX_10", label: "💱 Forex (10)" },
  { id: "INDICES_EQUITIES_10", label: "📈 Endeks & Hisse (10)" },
];

function formatCompactUsdVolume(v: number): string {
  if (!Number.isFinite(v) || v <= 0) return "—";
  if (v >= 1_000_000_000) return `$${(v / 1_000_000_000).toFixed(2)}B`;
  if (v >= 1_000_000) return `$${(v / 1_000_000).toFixed(1)}M`;
  if (v >= 1_000) return `$${(v / 1_000).toFixed(0)}K`;
  return `$${v.toFixed(0)}`;
}

function formatTradeTimeTr(sec: number | null | undefined): string {
  if (!sec) return "—";
  try {
    return new Date(sec * 1000).toLocaleString("tr-TR", {
      day: "2-digit",
      month: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return "—";
  }
}

function renderExchangeBadge(venue: string) {
  const v = (venue || "BINANCE").toUpperCase();
  if (v === "BINANCE") {
    return (
      <span className="px-1.5 py-0.5 rounded bg-amber-500/15 border border-amber-400/50 text-amber-300 text-[10px] font-mono font-semibold">
        🟡 Binance
      </span>
    );
  }
  if (v === "OKX") {
    return (
      <span className="px-1.5 py-0.5 rounded bg-slate-500/20 border border-slate-300/45 text-slate-200 text-[10px] font-mono font-semibold">
        ⚪ OKX
      </span>
    );
  }
  if (v === "BYBIT") {
    return (
      <span className="px-1.5 py-0.5 rounded bg-orange-500/15 border border-orange-400/50 text-orange-300 text-[10px] font-mono font-semibold">
        🟠 Bybit
      </span>
    );
  }
  return (
    <span className="px-1.5 py-0.5 rounded bg-sky-500/15 border border-sky-400/50 text-sky-300 text-[10px] font-mono font-semibold">
      🔵 Küresel CFD
    </span>
  );
}

function renderTierBadge(item: PoolPairEvaluationItem) {
  if (item.pool_tier === "CHAMPION_ACTIVE") {
    return (
      <span className="px-2 py-0.5 rounded-full bg-gold/20 border border-gold/60 text-gold text-[10.5px] font-semibold inline-flex items-center gap-1 whitespace-nowrap">
        <Award className="w-3 h-3" />
        <span>⭐ Aktif Vitrin</span>
      </span>
    );
  }
  if (item.pool_tier === "SPREAD_OR_CHOP_REJECTED") {
    return (
      <span className="px-2 py-0.5 rounded-full bg-short/15 border border-short/45 text-short text-[10.5px] font-semibold inline-flex items-center gap-1 whitespace-nowrap">
        <ShieldAlert className="w-3 h-3" />
        <span>🛡️ Makas/Testere Elendi</span>
      </span>
    );
  }
  return (
    <span className="px-2 py-0.5 rounded-full bg-[#131C2B] border border-[#283953] text-muted text-[10.5px] font-semibold inline-flex items-center gap-1 whitespace-nowrap">
      <Eye className="w-3 h-3 text-[#38BDF8]" />
      <span>👁️ Havuz Gözlem</span>
    </span>
  );
}

export function PoolUniverseReportView({
  onInspectSymbol,
}: {
  onInspectSymbol?: (symbol: string) => void;
} = {}) {
  const { setSelectedSymbol, setActiveTab, timeframe, showToast } = useTerminalStore(
    useShallow((s) => ({
      setSelectedSymbol: s.setSelectedSymbol,
      setActiveTab: s.setActiveTab,
      timeframe: s.timeframe,
      showToast: s.showToast,
    }))
  );

  const [overview, setOverview] = useState<PoolOverviewResponse | null>(() => getCachedPoolOverview());
  const [trades, setTrades] = useState<PoolBlindTradeItem[]>([]);
  const [subTab, setSubTab] = useState<"ranking" | "ledger">("ranking");
  const [groupFilter, setGroupFilter] = useState<PoolFilterKey>("ALL_80");
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [originFilter, setOriginFilter] = useState<"ALL" | "LIVE_BLIND" | "HISTORICAL_BLIND">("ALL");
  const [outcomeFilter, setOutcomeFilter] = useState<"ALL" | "WIN" | "LOSS" | "OPEN">("ALL");
  const [busyScan, setBusyScan] = useState<boolean>(false);
  const [pinningSym, setPinningSym] = useState<string | null>(null);

  const loadAll = useCallback(async (force: boolean = false) => {
    try {
      const [ov, tr] = await Promise.all([
        poolApi.getOverview(force),
        poolApi.getTrades({ limit: 300 }),
      ]);
      setOverview(ov);
      setTrades(tr.trades);
    } catch {
      // silent retry shield handles transient errors
    }
  }, []);

  useEffect(() => {
    void loadAll(true);
    const poll = window.setInterval(() => void loadAll(true), 6000);
    const onDelta = () => void loadAll(true);
    window.addEventListener("qe:pool-delta", onDelta);
    return () => {
      window.clearInterval(poll);
      window.removeEventListener("qe:pool-delta", onDelta);
    };
  }, [loadAll]);

  const handleScanNow = async () => {
    setBusyScan(true);
    try {
      const next = await poolApi.scanNow(false);
      setOverview(next);
      showToast(
        "🌐 80-Parite Havuz Taraması 5'li bellek-korumalı partiler halinde başlatıldı!",
        "ok"
      );
    } catch (err) {
      showToast(`Havuz taraması başlatılamadı: ${(err as Error).message}`, "err");
    } finally {
      setBusyScan(false);
    }
  };

  const handleTogglePin = async (item: PoolPairEvaluationItem) => {
    setPinningSym(item.symbol);
    try {
      const res = await poolApi.pinShowcase(item.symbol);
      setOverview(res.overview);
      showToast(
        res.pinned_showcase
          ? `📌 ${item.symbol} ⭐ Aktif Vitrin ve AI Otopilot havuzuna sabitlendi!`
          : `${item.symbol} vitrin sabitlemesi kaldırıldı.`,
        "ok"
      );
    } catch (err) {
      showToast((err as Error).message, "err");
    } finally {
      setPinningSym(null);
    }
  };

  const handleOpenChart = (symbol: string) => {
    saveSharedPairContext(symbol, timeframe);
    if (onInspectSymbol) {
      onInspectSymbol(symbol);
      return;
    }
    setSelectedSymbol(symbol);
    setActiveTab("terminal");
  };

  const filteredItems = useMemo(() => {
    const list = overview?.items ?? [];
    const q = searchQuery.trim().toLowerCase();
    return list.filter((it) => {
      if (groupFilter === "CHAMPIONS" && it.pool_tier !== "CHAMPION_ACTIVE") return false;
      if (
        groupFilter !== "ALL_80" &&
        groupFilter !== "CHAMPIONS" &&
        it.pool_group !== groupFilter
      ) {
        return false;
      }
      if (
        q &&
        !it.symbol.toLowerCase().includes(q) &&
        !it.display_name.toLowerCase().includes(q) &&
        !it.best_exchange.toLowerCase().includes(q)
      ) {
        return false;
      }
      return true;
    });
  }, [overview?.items, groupFilter, searchQuery]);

  const filteredTrades = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return trades.filter((t) => {
      if (originFilter !== "ALL" && t.trade_origin !== originFilter) return false;
      if (outcomeFilter === "OPEN" && t.status !== "OPEN") return false;
      if (outcomeFilter === "WIN" && !(t.status === "CLOSED" && t.net_pnl_usd > 0)) return false;
      if (outcomeFilter === "LOSS" && !(t.status === "CLOSED" && t.net_pnl_usd <= 0)) return false;
      if (
        q &&
        !t.symbol.toLowerCase().includes(q) &&
        !t.strategy_tr.toLowerCase().includes(q) &&
        !t.best_exchange.toLowerCase().includes(q)
      ) {
        return false;
      }
      return true;
    });
  }, [trades, originFilter, outcomeFilter, searchQuery]);

  const { version: engineVersion } = useEngineVersion();
  const summary = overview?.summary;
  const scanning = Boolean(summary?.scan_in_progress || busyScan);

  return (
    <div
      data-testid="pool-universe-report-view"
      className="flex-1 overflow-y-auto p-3 sm:p-5 space-y-4 bg-canvas text-ink"
    >
      {/* HEADER + ACTION BUTTONS */}
      <div className="flex flex-wrap items-start justify-between gap-3 bg-[#0B1018] border border-[#1E293B] rounded-2xl p-3.5 sm:p-4">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <Globe className="w-5 h-5 text-[#38BDF8] shrink-0" />
            <h1 className="text-base sm:text-lg font-bold text-ink">
              🌐 80-Parite Çoklu Borsa Havuzu &amp; Kör İşlem Raporu
            </h1>
            <span className="px-2 py-0.5 rounded-full bg-emerald-500/15 border border-emerald-400/50 text-emerald-300 text-[10.5px] font-mono font-semibold">
              Quant {engineVersion} (Orderflow + SMC + Killzone) · Zero-Lookahead · 5&apos;li Parti
            </span>
          </div>
          <p className="text-xs text-muted max-w-3xl">
            Binance, OKX, Bybit (Top 50 Kripto) ve Küresel CFD (10 Emtia · 10 Forex · 10 Endeks/Hisse) havuzunu
            gelecek sızıntısız (<code className="text-gold">candles[:t+1]</code>) tarar; kârlı şampiyonları ⭐ Aktif Vitrin
            ve 🤖 AI Otopilot evrenine terfi ettirir.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            data-testid="pool-scan-now-btn"
            onClick={() => void handleScanNow()}
            disabled={scanning}
            className="h-9 px-3.5 rounded-xl bg-[#132238] hover:bg-[#192D49] border border-[#38BDF8]/60 text-[#38BDF8] text-xs font-semibold inline-flex items-center gap-1.5 disabled:opacity-60"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${scanning ? "animate-spin" : ""}`} />
            <span>
              {scanning
                ? `Taranıyor (${summary?.current_batch_symbols?.[0] ?? "5'li Parti"}...)`
                : "🔄 Havuzu Şimdi Tara"}
            </span>
          </button>

          <a
            href={poolApi.getExportUrl("txt")}
            download="QUANTUM_EDGE_80_PARITE_KOR_RAPOR.txt"
            data-testid="pool-export-txt-btn"
            className="h-9 px-3.5 rounded-xl bg-gold/15 hover:bg-gold/25 border border-gold/60 text-gold text-xs font-semibold inline-flex items-center gap-1.5"
          >
            <Download className="w-3.5 h-3.5" />
            <span>📥 Detaylı Kör İşlem Raporu (.TXT)</span>
          </a>

          <a
            href={poolApi.getExportUrl("csv")}
            download="QUANTUM_EDGE_80_PARITE_KOR_RAPOR.csv"
            data-testid="pool-export-csv-btn"
            className="h-9 px-3 rounded-xl bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-400/55 text-emerald-300 text-xs font-semibold inline-flex items-center gap-1.5"
          >
            <FileSpreadsheet className="w-3.5 h-3.5" />
            <span>.CSV</span>
          </a>
        </div>
      </div>

      {/* TOP SUMMARY KPI STRIP */}
      <div className="grid grid-cols-2 md:grid-cols-5 gap-2.5 font-mono tabular-nums">
        <div className="p-3 rounded-xl bg-panel border border-hairline">
          <div className="text-[10.5px] font-sans text-muted">Taranan Havuz</div>
          <div className="text-base sm:text-lg font-bold text-ink mt-0.5">
            {summary?.scanned_count ?? 0} / {summary?.total_pool_size ?? 80}{" "}
            <span className="text-xs font-normal text-muted">Parite</span>
          </div>
          <div className="text-[10px] text-[#38BDF8] font-sans mt-0.5 truncate">
            {scanning && summary?.current_batch_symbols?.length
              ? `Aktif Parti: ${summary.current_batch_symbols.join(", ")}`
              : "5'li sıralı parti · <600MB RAM"}
          </div>
        </div>

        <div className="p-3 rounded-xl bg-panel border border-hairline">
          <div className="text-[10.5px] font-sans text-muted">Borsa Kaynakları</div>
          <div className="text-xs sm:text-sm font-bold text-ink mt-1 font-sans">
            Binance · OKX · Bybit · CFD
          </div>
          <div className="text-[10px] text-emerald-300 mt-0.5">
            En dar makas (bps) otomatik seçilir
          </div>
        </div>

        <div className="p-3 rounded-xl bg-panel border border-gold/40">
          <div className="text-[10.5px] font-sans text-muted">⭐ Vitrine Terfi Şampiyonlar</div>
          <div className="text-base sm:text-lg font-bold text-gold mt-0.5">
            {summary?.champion_count ?? 17}{" "}
            <span className="text-xs font-normal text-muted">/ Maks 20</span>
          </div>
          <div className="text-[10px] text-muted font-sans mt-0.5">
            👁️ {summary?.shadow_count ?? 0} Gözlem · 🛡️ {summary?.rejected_count ?? 0} Elendi
          </div>
        </div>

        <div className="p-3 rounded-xl bg-panel border border-hairline">
          <div className="text-[10.5px] font-sans text-muted">Havuz Kör İşlem Net Kâr</div>
          <div
            className={`text-base sm:text-lg font-bold mt-0.5 ${
              (summary?.net_pnl_usd ?? 0) >= 0 ? "text-long" : "text-short"
            }`}
          >
            {(summary?.net_pnl_usd ?? 0) >= 0 ? "+" : ""}$
            {(summary?.net_pnl_usd ?? 0).toFixed(2)}{" "}
            <span className="text-xs">
              ({(summary?.net_r ?? 0) >= 0 ? "+" : ""}
              {(summary?.net_r ?? 0).toFixed(1)}R)
            </span>
          </div>
          <div className="text-[10px] text-muted font-sans mt-0.5">
            {summary?.open_blind_count ?? 0} Açık · {summary?.closed_blind_count ?? 0} Kapanan ($25 Baz)
          </div>
        </div>

        <div className="p-3 rounded-xl bg-panel border border-hairline col-span-2 md:col-span-1">
          <div className="text-[10.5px] font-sans text-muted">Ort. Kâr Faktörü (PF)</div>
          <div className="text-base sm:text-lg font-bold text-[#38BDF8] mt-0.5">
            {(summary?.avg_pf ?? 1.0).toFixed(2)}{" "}
            <span className="text-xs text-emerald-300">
              (WR %{(summary?.avg_win_rate_pct ?? 0).toFixed(1)})
            </span>
          </div>
          <div className="text-[10px] text-muted font-sans mt-0.5">
            Komisyon &amp; makas düşülmüş net
          </div>
        </div>
      </div>

      {/* SUB-TABS + SEARCH & FILTER BAR */}
      <div className="flex flex-wrap items-center justify-between gap-2.5 bg-panel border border-hairline rounded-xl p-2.5">
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            data-testid="pool-subtab-ranking"
            onClick={() => setSubTab("ranking")}
            className={`h-8 px-3 rounded-lg text-xs font-semibold transition-colors ${
              subTab === "ranking"
                ? "bg-[#152236] border border-[#38BDF8]/60 text-[#38BDF8]"
                : "bg-canvas border border-hairline text-muted hover:text-ink"
            }`}
          >
            🏆 80-Parite Performans &amp; Borsa Sıralaması ({overview?.items.length ?? 80})
          </button>
          <button
            type="button"
            data-testid="pool-subtab-ledger"
            onClick={() => setSubTab("ledger")}
            className={`h-8 px-3 rounded-lg text-xs font-semibold transition-colors ${
              subTab === "ledger"
                ? "bg-[#152236] border border-gold/60 text-gold"
                : "bg-canvas border border-hairline text-muted hover:text-ink"
            }`}
          >
            📋 Açılan Kör İşlemler &amp; Durum Değerlendirme Defteri ({trades.length})
          </button>
        </div>

        <div className="relative min-w-[210px] flex-1 sm:flex-initial">
          <Search className="w-3.5 h-3.5 text-muted absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
          <input
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="80 parite, borsa veya strateji ara..."
            className="w-full h-8 pl-8 pr-3 rounded-lg bg-canvas border border-hairline text-xs font-mono text-ink placeholder:text-muted outline-none focus:border-[#38BDF8]/60"
          />
        </div>
      </div>

      {/* SUB-TAB 1: 80-PAIR PERFORMANCE & EXCHANGE MATRIX */}
      {subTab === "ranking" && (
        <div className="space-y-3">
          <div className="flex flex-wrap items-center gap-1.5">
            {GROUP_FILTERS.map((gf) => (
              <button
                key={gf.id}
                type="button"
                data-testid={`pool-filter-${gf.id}`}
                onClick={() => setGroupFilter(gf.id)}
                className={`h-7 px-2.5 rounded-lg text-[11px] font-semibold border transition-colors ${
                  groupFilter === gf.id
                    ? "bg-gold/15 border-gold/60 text-gold"
                    : "bg-panel border-hairline text-muted hover:text-ink"
                }`}
              >
                {gf.label}
              </button>
            ))}
          </div>

          <div className="rounded-xl border border-hairline bg-panel overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-hairline bg-[#0B0F17] text-[10.5px] text-muted uppercase">
                  <th className="py-2.5 px-2.5">#</th>
                  <th className="py-2.5 px-2.5">Parite &amp; En İyi Borsa</th>
                  <th className="py-2.5 px-2.5">Canlı Fiyat &amp; 24s Hacim</th>
                  <th className="py-2.5 px-2.5">Durum</th>
                  <th className="py-2.5 px-2.5 text-right">Kör İşlem</th>
                  <th className="py-2.5 px-2.5 text-right">İsabet (WR)</th>
                  <th className="py-2.5 px-2.5 text-right">Net PF</th>
                  <th className="py-2.5 px-2.5 text-right">Net Kâr ($ / R)</th>
                  <th className="py-2.5 px-2.5">En İyi Çalışan Strateji</th>
                  <th className="py-2.5 px-2.5 text-right">Aksiyon</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-hairline font-mono tabular-nums">
                {filteredItems.map((it) => (
                  <tr key={it.symbol} className="hover:bg-elevated/45 transition-colors">
                    <td className="py-2 px-2.5 text-muted">{it.rank}</td>
                    <td className="py-2 px-2.5">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="font-bold text-ink">{it.symbol}</span>
                        {renderExchangeBadge(it.best_exchange)}
                        <span className="text-[10px] text-muted">{it.avg_spread_bps.toFixed(1)} bps</span>
                      </div>
                      <div className="text-[10.5px] font-sans text-muted truncate max-w-[210px]">
                        {it.display_name}
                      </div>
                    </td>
                    <td className="py-2 px-2.5">
                      <div className="flex items-center gap-1.5">
                        <span className="font-bold text-ink">
                          {it.live_price > 0 ? it.live_price.toFixed(it.decimals) : "—"}
                        </span>
                        <span
                          className={`text-[10.5px] ${
                            it.change_24h_pct >= 0 ? "text-long" : "text-short"
                          }`}
                        >
                          {it.change_24h_pct >= 0 ? "+" : ""}
                          {it.change_24h_pct.toFixed(2)}%
                        </span>
                      </div>
                      <div className="text-[10px] font-sans text-muted flex items-center gap-1.5">
                        <span>Hacim: {formatCompactUsdVolume(it.volume_24h_usd)}</span>
                        <span>·</span>
                        <span className={it.market_open ? "text-long" : "text-indigo-300"}>
                          {it.market_open ? "🟢 Açık" : "🌙 Kapalı"}
                        </span>
                      </div>
                    </td>
                    <td className="py-2 px-2.5 font-sans">{renderTierBadge(it)}</td>
                    <td className="py-2 px-2.5 text-right text-ink">{it.blind_trades_count}</td>
                    <td className="py-2 px-2.5 text-right">
                      <span className={it.win_rate_pct >= 52 ? "text-long font-semibold" : "text-ink"}>
                        %{it.win_rate_pct.toFixed(1)}
                      </span>
                    </td>
                    <td className="py-2 px-2.5 text-right">
                      <span
                        className={
                          it.net_profit_factor >= 1.4
                            ? "text-gold font-bold"
                            : it.net_profit_factor >= 1.0
                              ? "text-ink"
                              : "text-short"
                        }
                      >
                        {it.net_profit_factor.toFixed(2)}
                      </span>
                    </td>
                    <td className="py-2 px-2.5 text-right">
                      <span className={it.net_pnl_usd >= 0 ? "text-long font-bold" : "text-short font-bold"}>
                        {it.net_pnl_usd >= 0 ? "+" : ""}${it.net_pnl_usd.toFixed(2)}
                      </span>
                      <div className="text-[10px] text-muted">
                        ({it.net_r >= 0 ? "+" : ""}
                        {it.net_r.toFixed(2)}R)
                      </div>
                    </td>
                    <td className="py-2 px-2.5 font-sans text-[11px] text-emerald-200 max-w-[220px] truncate">
                      {it.best_strategy_tr}
                    </td>
                    <td className="py-2 px-2.5 text-right">
                      <div className="inline-flex items-center gap-1 font-sans">
                        <button
                          type="button"
                          disabled={pinningSym === it.symbol}
                          onClick={() => void handleTogglePin(it)}
                          title="Aktif Vitrine ve AI Otopilot listesine sabitle / kaldır"
                          className={`h-7 px-2 rounded-lg border text-[10.5px] font-semibold inline-flex items-center gap-1 whitespace-nowrap ${
                            it.pinned_showcase
                              ? "bg-gold/20 border-gold text-gold"
                              : "bg-canvas border-hairline text-muted hover:text-ink"
                          }`}
                        >
                          <Pin className="w-3 h-3" />
                          <span>{it.pinned_showcase ? "Sabit" : "Vitrine Sabitle"}</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => handleOpenChart(it.symbol)}
                          className="h-7 px-2 rounded-lg bg-[#132238] hover:bg-[#192D49] border border-[#38BDF8]/50 text-[#38BDF8] text-[10.5px] font-semibold inline-flex items-center gap-1 whitespace-nowrap"
                        >
                          <CandlestickChart className="w-3 h-3" />
                          <span>Grafiği Aç</span>
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* SUB-TAB 2: BLIND TRADES & AI EVALUATION LEDGER */}
      {subTab === "ledger" && (
        <div className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1.5">
              {(
                [
                  ["ALL", "Tüm Kaynaklar"],
                  ["LIVE_BLIND", "🟢 Canlı Kör İşlemler"],
                  ["HISTORICAL_BLIND", "📜 30G Geçmiş Kör Test"],
                ] as const
              ).map(([id, lbl]) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => setOriginFilter(id)}
                  className={`h-7 px-2.5 rounded-lg text-[11px] font-semibold border ${
                    originFilter === id
                      ? "bg-[#152236] border-[#38BDF8]/60 text-[#38BDF8]"
                      : "bg-panel border-hairline text-muted hover:text-ink"
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              {(
                [
                  ["ALL", "Tüm Sonuçlar"],
                  ["WIN", "✅ Kazananlar"],
                  ["LOSS", "❌ Stop Olanlar"],
                  ["OPEN", "⏳ Açık Kör İşlemler"],
                ] as const
              ).map(([id, lbl]) => (
                <button
                  key={id}
                  type="button"
                  onClick={() => setOutcomeFilter(id)}
                  className={`h-7 px-2.5 rounded-lg text-[11px] font-semibold border ${
                    outcomeFilter === id
                      ? "bg-gold/15 border-gold/60 text-gold"
                      : "bg-panel border-hairline text-muted hover:text-ink"
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>
          </div>

          {filteredTrades.length === 0 ? (
            <div className="p-8 rounded-xl bg-panel border border-hairline text-center space-y-2">
              <TrendingUp className="w-6 h-6 text-gold mx-auto" />
              <div className="text-sm font-semibold text-ink">
                Seçili filtrede henüz kör işlem kaydı yok
              </div>
              <p className="text-xs text-muted max-w-md mx-auto">
                Üstteki <strong>🔄 Havuzu Şimdi Tara</strong> butonuna tıklayarak 80 paritede 30 günlük
                nedensel kör işlemleri ve canlı sinyalleri hemen üretebilirsiniz.
              </p>
            </div>
          ) : (
            <div className="space-y-2">
              {filteredTrades.map((t) => {
                const exitPx = t.exit_price ?? t.current_price;
                const isWin = t.status === "CLOSED" && t.net_pnl_usd > 0;
                const isOpen = t.status === "OPEN";
                return (
                  <div
                    key={t.id}
                    className="p-3 rounded-xl bg-panel border border-hairline space-y-1.5 font-mono text-xs tabular-nums"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="text-[11px] text-muted">{formatTradeTimeTr(t.entry_time)}</span>
                        <button
                          type="button"
                          onClick={() => handleOpenChart(t.symbol)}
                          className="font-bold text-ink hover:text-[#38BDF8] underline-offset-2 hover:underline"
                        >
                          {t.symbol}
                        </button>
                        {renderExchangeBadge(t.best_exchange)}
                        <span
                          className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                            t.direction === "BUY" ? "bg-long/15 text-long" : "bg-short/15 text-short"
                          }`}
                        >
                          {t.direction}
                        </span>
                        <span className="px-1.5 py-0.5 rounded bg-[#141E2E] border border-[#263854] text-[10px] font-sans text-[#38BDF8]">
                          {t.trade_origin === "LIVE_BLIND" ? "🟢 Canlı Kör" : "📜 30G Kör Test"} · {t.strategy_tr}
                        </span>
                      </div>

                      <div className="flex items-center gap-2">
                        <span
                          className={`font-bold ${
                            isOpen ? "text-gold" : isWin ? "text-long" : "text-short"
                          }`}
                        >
                          {isOpen
                            ? "⏳ AÇIK"
                            : `${t.net_pnl_usd >= 0 ? "+" : ""}$${t.net_pnl_usd.toFixed(2)} (${
                                t.net_r >= 0 ? "+" : ""
                              }${t.net_r.toFixed(2)}R)`}
                        </span>
                      </div>
                    </div>

                    <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-muted">
                      <span>
                        Giriş → Çıkış: <strong className="text-ink">{t.entry_price} → {exitPx}</strong> · SL:{" "}
                        <strong className="text-short">{t.stop_loss}</strong> · TP1: {t.tp1_price} · TP2:{" "}
                        <strong className="text-long">{t.tp2_price}</strong>
                      </span>
                      <span>
                        MFE: <strong className="text-long">+{t.mfe_r.toFixed(2)}R</strong> · MAE:{" "}
                        <strong className="text-amber-300">{t.mae_r.toFixed(2)}R</strong> · Komisyon:{" "}
                        <strong className="text-ink">${t.fee_usd.toFixed(3)}</strong>
                      </span>
                    </div>

                    <div
                      className={`px-2.5 py-1.5 rounded-lg border font-sans text-[11px] leading-snug ${
                        isOpen
                          ? "bg-gold/10 border-gold/30 text-gold"
                          : isWin
                            ? "bg-emerald-500/10 border-emerald-400/30 text-emerald-200"
                            : "bg-amber-500/10 border-amber-400/30 text-amber-200"
                      }`}
                    >
                      {t.ai_evaluation_tr}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
