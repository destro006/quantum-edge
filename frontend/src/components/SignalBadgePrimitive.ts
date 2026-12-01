import type {
  ISeriesPrimitive,
  ISeriesPrimitivePaneRenderer,
  ISeriesPrimitivePaneView,
  SeriesAttachedParameter,
  Time,
} from "lightweight-charts";

/**
 * BUY / SELL callouts drawn on the chart: a green (BUY) or red (SELL) pill with white bold text and a pointer
 * that touches the candle's low / high. Native series markers only draw plain text next to an arrow, which got
 * lost between candles; the white rim and shadow keep the badge readable on top of same-coloured candles.
 */
export interface SignalBadge {
  time: number;
  /** Bar low for BUY (badge goes under it), bar high for SELL (badge goes over it) */
  price: number;
  direction: "BUY" | "SELL";
  text: string;
  fill: string;
  /** Bottom colour of the badge gradient */
  fillDark: string;
  /** Rim colour (default white); Supertrend badges use gold */
  rim?: string;
  /** Extra distance from the candle in px, so a second badge on the same bar does not cover the first */
  offsetPx?: number;
}

interface RenderedBadge {
  x: number;
  y: number;
  up: boolean;
  text: string;
  fill: string;
  fillDark: string;
  rim: string;
  offsetPx: number;
}

/** Space between the candle's low/high and the tip of the badge's pointer */
const TIP_GAP_PX = 3;
const POINTER_PX = 6;

class BadgeRenderer implements ISeriesPrimitivePaneRenderer {
  private badges: RenderedBadge[] = [];

  update(b: RenderedBadge[]) {
    this.badges = b;
  }

  draw(target: {
    useBitmapCoordinateSpace: (
      cb: (s: { context: CanvasRenderingContext2D; horizontalPixelRatio: number; verticalPixelRatio: number }) => void,
    ) => void;
  }) {
    if (this.badges.length === 0) return;
    target.useBitmapCoordinateSpace(({ context: ctx, horizontalPixelRatio: hr, verticalPixelRatio: vr }) => {
      ctx.save();
      ctx.font = `700 ${Math.round(12 * vr)}px system-ui, -apple-system, "Segoe UI", Roboto, sans-serif`;
      ctx.textBaseline = "middle";
      const padX = 8 * hr;
      const h = 21 * vr;
      const r = 10 * vr; // fully rounded pill
      const ptr = POINTER_PX * vr;
      const ptrHalf = 5 * hr;
      for (const b of this.badges) {
        const w = ctx.measureText(b.text).width + padX * 2;
        const cx = b.x * hr;
        const gap = (TIP_GAP_PX + b.offsetPx) * vr;
        const tipY = b.up ? b.y * vr + gap : b.y * vr - gap;
        const top = b.up ? tipY + ptr : tipY - ptr - h;
        const left = cx - w / 2;
        const bottom = top + h;

        // Speech-bubble outline: pill + pointer touching the candle (BUY points up to the low, SELL down to the high)
        ctx.beginPath();
        ctx.moveTo(left + r, top);
        if (b.up) {
          ctx.lineTo(cx - ptrHalf, top);
          ctx.lineTo(cx, tipY);
          ctx.lineTo(cx + ptrHalf, top);
        }
        ctx.arcTo(left + w, top, left + w, bottom, r);
        ctx.arcTo(left + w, bottom, left, bottom, r);
        if (!b.up) {
          ctx.lineTo(cx + ptrHalf, bottom);
          ctx.lineTo(cx, tipY);
          ctx.lineTo(cx - ptrHalf, bottom);
        }
        ctx.arcTo(left, bottom, left, top, r);
        ctx.arcTo(left, top, left + w, top, r);
        ctx.closePath();

        ctx.shadowColor = "rgba(0, 0, 0, 0.6)";
        ctx.shadowBlur = 8 * vr;
        ctx.shadowOffsetY = 1.5 * vr;
        const grad = ctx.createLinearGradient(0, top, 0, bottom);
        grad.addColorStop(0, b.fill);
        grad.addColorStop(1, b.fillDark);
        ctx.fillStyle = grad;
        ctx.fill();
        ctx.shadowColor = "transparent";
        // A light rim separates the badge from same-coloured candles behind it
        ctx.lineWidth = 1.4 * vr;
        ctx.strokeStyle = b.rim;
        ctx.stroke();

        ctx.fillStyle = "#FFFFFF";
        ctx.fillText(b.text, left + padX, top + h / 2 + 0.5 * vr);
      }
      ctx.restore();
    });
  }
}

class BadgeView implements ISeriesPrimitivePaneView {
  private impl = new BadgeRenderer();

  constructor(private readonly source: SignalBadgePrimitive) {}

  update() {
    this.impl.update(this.source.rendered());
  }

  renderer(): ISeriesPrimitivePaneRenderer {
    this.update();
    return this.impl;
  }

  zOrder(): "bottom" | "normal" | "top" {
    return "top";
  }
}

export class SignalBadgePrimitive implements ISeriesPrimitive<Time> {
  private badges: SignalBadge[] = [];
  private param: SeriesAttachedParameter<Time> | null = null;
  private view = new BadgeView(this);

  setBadges(b: SignalBadge[]) {
    this.badges = b;
    this.param?.requestUpdate();
  }

  attached(p: SeriesAttachedParameter<Time>) {
    this.param = p;
  }

  detached() {
    this.param = null;
  }

  updateAllViews() {
    this.view.update();
  }

  paneViews() {
    return [this.view];
  }

  rendered(): RenderedBadge[] {
    if (!this.param || this.badges.length === 0) return [];
    const { chart, series } = this.param;
    const ts = chart.timeScale();
    // Zoomed out, the full "▲ BUY ✅ +1.2R" text would pile up; a short "BUY" / "SELL" badge stays readable
    const compact = Number(ts.options().barSpacing) < 6;
    const out: RenderedBadge[] = [];
    for (const b of this.badges) {
      const x = ts.timeToCoordinate(b.time as unknown as Time);
      const y = series.priceToCoordinate(b.price);
      if (x === null || y === null) continue;
      const short = b.direction === "BUY" ? "BUY" : "SELL";
      const text = compact ? (b.text.startsWith("ST ") ? `ST ${short}` : short) : b.text;
      out.push({
        x,
        y,
        up: b.direction === "BUY",
        text,
        fill: b.fill,
        fillDark: b.fillDark,
        rim: b.rim ?? "rgba(255, 255, 255, 0.85)",
        offsetPx: b.offsetPx ?? 0,
      });
    }
    return out;
  }
}
