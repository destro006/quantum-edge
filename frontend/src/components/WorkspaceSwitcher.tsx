"use client";

import { MemberPill } from "@/components/auth/MemberPill";
import { useIsAdmin } from "@/components/auth/AuthProvider";
import { useEffect } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { FlaskConical, Gem, Zap } from "lucide-react";
import { getSavedSizeDisplayMode, setSavedSizeDisplayMode, type SizeDisplayMode } from "@/lib/lots";

export type ActiveWorkspaceId = "pro" | "personal" | "test";

export const SHARED_PAIR_STORAGE_KEY = "qe_shared_pair_context_v1";

export interface SharedPairContext {
  symbol: string;
  timeframe: string;
  unitMode?: SizeDisplayMode;
  updatedAt: number;
}

export interface TestOrderDraftHandoff {
  symbol: string;
  timeframe?: string;
  direction?: "BUY" | "SELL";
  lot_size?: number | null;
  budget_usd?: number | null;
  entry_price?: number | null;
  stop_loss?: number | null;
  tp1?: number | null;
  tp2?: number | null;
  leverage?: number | null;
  mt5_margin_leverage?: number | null;
  auto_execute?: boolean;
}

export function saveSharedPairContext(
  symbol?: string | null,
  timeframe?: string | null,
  unitMode?: SizeDisplayMode | null
): void {
  if (typeof window === "undefined") return;
  const cleanSym = (symbol || "").trim().toUpperCase();
  const cleanTf = (timeframe || "").trim().toLowerCase();
  if (!cleanSym) return;
  try {
    const prevRaw = window.localStorage.getItem(SHARED_PAIR_STORAGE_KEY);
    const prev = prevRaw ? (JSON.parse(prevRaw) as Partial<SharedPairContext>) : {};
    const resolvedUnit = unitMode ?? getSavedSizeDisplayMode();
    const next: SharedPairContext = {
      symbol: cleanSym,
      timeframe: cleanTf || prev.timeframe || "5m",
      unitMode: resolvedUnit === "LOT" ? "LOT" : "USD",
      updatedAt: Date.now(),
    };
    window.localStorage.setItem(SHARED_PAIR_STORAGE_KEY, JSON.stringify(next));
  } catch {
    // ignore storage errors
  }
}

export function readSharedPairContext(): SharedPairContext | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = window.localStorage.getItem(SHARED_PAIR_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<SharedPairContext>;
    if (!parsed || typeof parsed.symbol !== "string" || !parsed.symbol.trim()) return null;
    const unitMode: SizeDisplayMode = parsed.unitMode === "LOT" ? "LOT" : "USD";
    if (parsed.unitMode === "LOT" || parsed.unitMode === "USD") {
      setSavedSizeDisplayMode(unitMode);
    }
    return {
      symbol: parsed.symbol.trim().toUpperCase(),
      timeframe: typeof parsed.timeframe === "string" && parsed.timeframe.trim() ? parsed.timeframe.trim() : "5m",
      unitMode,
      updatedAt: Number(parsed.updatedAt || 0),
    };
  } catch {
    return null;
  }
}

export function buildWorkspaceHref(
  basePath: "/" | "/ozel" | "/test",
  symbol?: string | null,
  timeframe?: string | null
): string {
  const q = new URLSearchParams();
  if (symbol && symbol.trim()) q.set("symbol", symbol.trim().toUpperCase());
  if (timeframe && timeframe.trim()) q.set("tf", timeframe.trim().toLowerCase());
  const qs = q.toString();
  return qs ? `${basePath}?${qs}` : basePath;
}

export function buildTestWorkspaceHref(draft: TestOrderDraftHandoff): string {
  const q = new URLSearchParams();
  q.set("symbol", draft.symbol.trim().toUpperCase());
  if (draft.timeframe) q.set("tf", draft.timeframe.trim().toLowerCase());
  if (draft.direction === "BUY" || draft.direction === "SELL") q.set("side", draft.direction);
  if (draft.lot_size != null && draft.lot_size > 0) q.set("lot", String(draft.lot_size));
  if (draft.budget_usd != null && draft.budget_usd >= 1) q.set("budget", String(draft.budget_usd));
  if (draft.entry_price != null && draft.entry_price > 0) q.set("entry", String(draft.entry_price));
  if (draft.stop_loss != null && draft.stop_loss > 0) q.set("sl", String(draft.stop_loss));
  if (draft.tp1 != null && draft.tp1 > 0) q.set("tp1", String(draft.tp1));
  if (draft.tp2 != null && draft.tp2 > 0) q.set("tp2", String(draft.tp2));
  if (draft.leverage != null && draft.leverage >= 1) q.set("lev", String(draft.leverage));
  if (draft.mt5_margin_leverage != null && draft.mt5_margin_leverage >= 1) {
    q.set("mt5lev", String(draft.mt5_margin_leverage));
  }
  if (draft.auto_execute) {
    q.set("autoexec", "1");
  }
  return `/test?${q.toString()}`;
}

export function WorkspaceSwitcher({
  active,
  symbol,
  timeframe,
  isTr = true,
}: {
  active: ActiveWorkspaceId;
  symbol?: string;
  timeframe?: string;
  isTr?: boolean;
}) {
  const router = useRouter();
  const isAdmin = useIsAdmin();
  const proHref = buildWorkspaceHref("/", symbol, timeframe);
  // Personal keeps its own last pair / timeframe, so switching in does not carry another workspace's pair
  const ozelHref = "/ozel";
  const testHref = buildWorkspaceHref("/test", symbol, timeframe);

  useEffect(() => {
    try {
      router.prefetch("/");
      router.prefetch("/ozel");
      if (isAdmin) router.prefetch("/test");
    } catch {
      // ignore in non-router test contexts
    }
  }, [router, isAdmin]);

  const onPersist = () => {
    saveSharedPairContext(symbol, timeframe);
  };

  return (
    <>
    <nav
      data-testid="workspace-switcher"
      aria-label={isTr ? "Üst Çalışma Alanı Seçici" : "Top Workspace Switcher"}
      className="min-h-[34px] sm:min-h-[36px] p-0.5 rounded-xl bg-[#080B0F] border border-[#243044] inline-flex items-center gap-0.5 shrink-0 select-none text-[11px] sm:text-xs font-semibold"
    >
      {/* TAB 1: ⚡ Pro (/) — Gold #D4A84B */}
      {active === "pro" ? (
        <span
          data-testid="workspace-tab-pro"
          aria-current="page"
          className="min-h-[28px] sm:min-h-[32px] px-2 lg:px-2.5 rounded-lg bg-[#151C26] border border-[#D4A84B]/60 text-[#D4A84B] inline-flex items-center gap-1 whitespace-nowrap shadow-[0_0_10px_rgba(212,168,75,0.16)]"
        >
          <Zap className="w-3 h-3 sm:w-3.5 sm:h-3.5 shrink-0" />
          <span>Pro</span>
        </span>
      ) : (
        <Link
          href={proHref}
          onClick={onPersist}
          data-testid="workspace-tab-pro"
          className="min-h-[28px] sm:min-h-[32px] px-2 lg:px-2.5 rounded-lg text-muted hover:text-[#D4A84B] hover:bg-[#151C26]/75 inline-flex items-center gap-1 whitespace-nowrap transition-colors"
        >
          <Zap className="w-3 h-3 sm:w-3.5 sm:h-3.5 text-[#D4A84B] shrink-0" />
          <span>Pro</span>
        </Link>
      )}

      {/* TAB 2: 💎 Kişisel Alan (/ozel) — Emerald #00C896 */}
      {active === "personal" ? (
        <span
          data-testid="workspace-tab-personal"
          aria-current="page"
          className="min-h-[28px] sm:min-h-[32px] px-2 lg:px-2.5 rounded-lg bg-[#151C26] border border-[#00C896]/60 text-[#00C896] inline-flex items-center gap-1 whitespace-nowrap shadow-[0_0_10px_rgba(0,200,150,0.16)]"
        >
          <Gem className="w-3 h-3 sm:w-3.5 sm:h-3.5 shrink-0" />
          <span className="hidden lg:inline">{isTr ? "Kişisel Alan" : "Personal"}</span>
          <span className="lg:hidden">{isTr ? "Kişisel" : "Solo"}</span>
        </span>
      ) : (
        <Link
          href={ozelHref}
          onClick={onPersist}
          data-testid="workspace-tab-personal"
          className="min-h-[28px] sm:min-h-[32px] px-2 lg:px-2.5 rounded-lg text-muted hover:text-[#00C896] hover:bg-[#151C26]/75 inline-flex items-center gap-1 whitespace-nowrap transition-colors"
        >
          <Gem className="w-3 h-3 sm:w-3.5 sm:h-3.5 text-[#00C896] shrink-0" />
          <span className="hidden lg:inline">{isTr ? "Kişisel Alan" : "Personal"}</span>
          <span className="lg:hidden">{isTr ? "Kişisel" : "Solo"}</span>
        </Link>
      )}

      {/* TAB 3: 🧪 Test & Simülasyon (/test) — Sky Cyan #38BDF8 */}
      {active === "test" ? (
        <span
          data-testid="workspace-tab-test"
          aria-current="page"
          className="min-h-[28px] sm:min-h-[32px] px-2 lg:px-2.5 rounded-lg bg-[#151C26] border border-[#38BDF8]/65 text-[#38BDF8] inline-flex items-center gap-1 whitespace-nowrap shadow-[0_0_10px_rgba(56,189,248,0.18)]"
        >
          <FlaskConical className="w-3 h-3 sm:w-3.5 sm:h-3.5 shrink-0" />
          <span className="hidden lg:inline">{isTr ? "Test & Simülasyon" : "Test & Sim"}</span>
          <span className="lg:hidden">Test</span>
        </span>
      ) : !isAdmin ? null : (
        <Link
          href={testHref}
          onClick={onPersist}
          data-testid="workspace-tab-test"
          className="min-h-[28px] sm:min-h-[32px] px-2 lg:px-2.5 rounded-lg text-muted hover:text-[#38BDF8] hover:bg-[#151C26]/75 inline-flex items-center gap-1 whitespace-nowrap transition-colors"
        >
          <FlaskConical className="w-3 h-3 sm:w-3.5 sm:h-3.5 text-[#38BDF8] shrink-0" />
          <span className="hidden lg:inline">{isTr ? "Test & Simülasyon" : "Test & Sim"}</span>
          <span className="lg:hidden">Test</span>
        </Link>
      )}
    </nav>
    <MemberPill />
    </>
  );
}
