"use client";

import { useId, useMemo } from "react";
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

  const geo = useMemo(() => {
    if (points.length < 2) return null;
    const W = 640;
    const H = 180;
    const PAD_Y = 14;
    const values = points.map((p) => p.equity);
    const min = Math.min(baseline, ...values);
    const max = Math.max(baseline, ...values);
    const span = Math.max(max - min, baseline * 0.0005);
    const t0 = points[0].t;
    const tSpan = Math.max(points[points.length - 1].t - t0, 1);
    const x = (t: number) => ((t - t0) / tSpan) * W;
    const y = (v: number) => PAD_Y + (1 - (v - min) / span) * (H - PAD_Y * 2);
    const line = points
      .map((p, i) => `${i === 0 ? "M" : "L"}${x(p.t).toFixed(1)},${y(p.equity).toFixed(1)}`)
      .join(" ");
    return {
      W,
      H,
      line,
      area: `${line} L${W},${H} L0,${H} Z`,
      baseY: y(baseline),
      min,
      max,
      last: values[values.length - 1],
    };
  }, [points, baseline]);

  if (!geo) {
    return (
      <div className="h-44 flex items-center justify-center text-xs text-muted text-center px-6">
        {emptyText}
      </div>
    );
  }

  const stroke = geo.last >= baseline ? "#00C896" : "#F2495C";

  return (
    <div className="relative">
      <svg
        viewBox={`0 0 ${geo.W} ${geo.H}`}
        preserveAspectRatio="none"
        className="w-full h-44"
        role="img"
        aria-label={isTr ? `Sermaye eğrisi, son değer ${fmtUsd(geo.last)}` : `Equity curve, latest ${fmtUsd(geo.last)}`}
      >
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={stroke} stopOpacity="0.22" />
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
          strokeWidth="1.6"
          strokeLinejoin="round"
          vectorEffect="non-scaling-stroke"
        />
      </svg>
      <div className="absolute top-1 right-2 text-[10px] font-mono text-muted tabular-nums">
        {isTr ? "Zirve" : "High"} {fmtUsd(geo.max)}
      </div>
      <div className="absolute bottom-1 right-2 text-[10px] font-mono text-muted tabular-nums">
        {isTr ? "Dip" : "Low"} {fmtUsd(geo.min)}
      </div>
    </div>
  );
}
