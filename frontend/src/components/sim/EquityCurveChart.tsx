"use client";

import { useId, useMemo, useState } from "react";
import type { EquityPoint } from "@/lib/types";
import { fmtUsd } from "@/lib/format";
import { useTerminalStore } from "@/store/useTerminalStore";

export function EquityCurveChart({
  points,
  baseline,
  emptyText,
}: {
  points: EquityPoint[];
  baseline: number;
  emptyText: string;
}) {
  const gradId = `eq-${useId().replace(/:/g, "")}`;
  const locale = useTerminalStore((s) => s.locale);
  const isTr = locale === "tr";
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const normalizedPoints = useMemo<EquityPoint[]>(() => {
    const nowSec = Math.floor(Date.now() / 1000);
    if (!points || points.length === 0) {
      return [
        { t: nowSec - 60, equity: baseline },
        { t: nowSec, equity: baseline },
      ];
    }
    if (points.length === 1) {
      return [{ t: points[0].t - 60, equity: baseline }, points[0]];
    }
    return points;
  }, [points, baseline]);

  const geo = useMemo(() => {
    if (normalizedPoints.length < 2) return null;
    const W = 640;
    const H = 180;
    const PAD_Y = 16;
    const values = normalizedPoints.map((p) => p.equity);
    const min = Math.min(baseline, ...values);
    const max = Math.max(baseline, ...values);
    const span = Math.max(max - min, Math.max(baseline * 0.005, 0.2));
    const t0 = normalizedPoints[0].t;
    const tSpan = Math.max(normalizedPoints[normalizedPoints.length - 1].t - t0, 1);
    const x = (t: number) => ((t - t0) / tSpan) * W;
    const y = (v: number) => PAD_Y + (1 - (v - min) / span) * (H - PAD_Y * 2);
    const coords = normalizedPoints.map((p) => ({
      t: p.t,
      equity: p.equity,
      cx: x(p.t),
      cy: y(p.equity),
    }));
    const line = coords
      .map((c, i) => `${i === 0 ? "M" : "L"}${c.cx.toFixed(1)},${c.cy.toFixed(1)}`)
      .join(" ");
    return {
      W,
      H,
      coords,
      line,
      area: `${line} L${W},${H} L0,${H} Z`,
      baseY: y(baseline),
      min,
      max,
      last: values[values.length - 1],
    };
  }, [normalizedPoints, baseline]);

  if (!geo) {
    return (
      <div className="h-44 flex items-center justify-center text-xs text-muted text-center px-6">
        {emptyText}
      </div>
    );
  }

  const stroke = geo.last >= baseline ? "#00C896" : "#F2495C";
  const hovered = hoverIdx != null ? geo.coords[Math.min(geo.coords.length - 1, Math.max(0, hoverIdx))] : null;
  const hoverRetPct = hovered ? ((hovered.equity - baseline) / Math.max(baseline, 1e-6)) * 100 : 0;

  return (
    <div
      className="relative select-none"
      onMouseMove={(e) => {
        const rect = e.currentTarget.getBoundingClientRect();
        if (rect.width <= 0) return;
        const rel = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
        setHoverIdx(Math.round(rel * (geo.coords.length - 1)));
      }}
      onMouseLeave={() => setHoverIdx(null)}
    >
      <svg
        viewBox={`0 0 ${geo.W} ${geo.H}`}
        preserveAspectRatio="none"
        className="w-full h-44"
        role="img"
        aria-label={isTr ? `Sermaye eğrisi, son değer ${fmtUsd(geo.last)}` : `Equity curve, latest ${fmtUsd(geo.last)}`}
      >
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={stroke} stopOpacity="0.24" />
            <stop offset="100%" stopColor={stroke} stopOpacity="0" />
          </linearGradient>
        </defs>
        <line
          x1="0"
          x2={geo.W}
          y1={geo.baseY}
          y2={geo.baseY}
          stroke="#2C394B"
          strokeDasharray="4 4"
          vectorEffect="non-scaling-stroke"
        />
        <path d={geo.area} fill={`url(#${gradId})`} />
        <path
          d={geo.line}
          fill="none"
          stroke={stroke}
          strokeWidth="1.8"
          strokeLinejoin="round"
          vectorEffect="non-scaling-stroke"
        />
        {hovered && (
          <>
            <line
              x1={hovered.cx}
              x2={hovered.cx}
              y1="0"
              y2={geo.H}
              stroke="#D4AF37"
              strokeOpacity="0.55"
              strokeDasharray="3 3"
              vectorEffect="non-scaling-stroke"
            />
            <circle cx={hovered.cx} cy={hovered.cy} r="4" fill={stroke} stroke="#0B0F17" strokeWidth="1.5" />
          </>
        )}
      </svg>

      {hovered && (
        <div className="pointer-events-none absolute top-1.5 left-2 px-2 py-1 rounded bg-[#0B0F17]/95 border border-gold/40 text-[10px] font-mono tabular-nums text-ink shadow">
          <span className="text-muted mr-1.5">
            {new Date(hovered.t * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })}
          </span>
          <span className="font-bold">{fmtUsd(hovered.equity)}</span>{" "}
          <span className={hoverRetPct >= 0 ? "text-long" : "text-short"}>
            ({hoverRetPct >= 0 ? "+" : ""}%{hoverRetPct.toFixed(2)})
          </span>
        </div>
      )}

      <div className="absolute top-1 right-2 text-[10px] font-mono text-muted tabular-nums">
        {isTr ? "Zirve" : "High"} {fmtUsd(geo.max)}
      </div>
      <div className="absolute bottom-1 right-2 text-[10px] font-mono text-muted tabular-nums">
        {isTr ? "Başlangıç / Dip" : "Base / Low"} {fmtUsd(geo.min)}
      </div>
    </div>
  );
}
