import type {
  ISeriesPrimitive,
  ISeriesPrimitivePaneRenderer,
  ISeriesPrimitivePaneView,
  SeriesAttachedParameter,
  Time,
} from "lightweight-charts";

/**
 * Filled BUY / SELL badges drawn on the chart. Native series markers can only draw plain text next to the
 * arrow, which got lost between candles; a solid pill with dark bold text stays readable on any candle.
 */
export interface SignalBadge {
  time: number;
  /** Bar low for BUY (badge goes under it), bar high for SELL (badge goes over it) */
  price: number;
  direction: "BUY" | "SELL";
  text: string;
  fill: string;
}

interface RenderedBadge {
  x: number;
  y: number;
  up: boolean;
  text: string;
  fill: string;
}

/** Gap between the bar extreme and the badge, leaving room for the native arrow marker */
const ARROW_GAP_PX = 24;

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
      ctx.font = `700 ${Math.round(11 * vr)}px system-ui, -apple-system, "Segoe UI", sans-serif`;
      ctx.textBaseline = "middle";
      const padX = 6 * hr;
      const h = 18 * vr;
      const r = 5 * vr;
      for (const b of this.badges) {
        const w = ctx.measureText(b.text).width + padX * 2;
        const cx = b.x * hr;
        const top = b.up ? b.y * vr + ARROW_GAP_PX * vr : b.y * vr - ARROW_GAP_PX * vr - h;
        const left = cx - w / 2;
        ctx.shadowColor = "rgba(0,0,0,0.55)";
        ctx.shadowBlur = 6 * vr;
        ctx.fillStyle = b.fill;
        ctx.beginPath();
        ctx.moveTo(left + r, top);
        ctx.arcTo(left + w, top, left + w, top + h, r);
        ctx.arcTo(left + w, top + h, left, top + h, r);
        ctx.arcTo(left, top + h, left, top, r);
        ctx.arcTo(left, top, left + w, top, r);
        ctx.closePath();
        ctx.fill();
        ctx.shadowBlur = 0;
        ctx.fillStyle = "#05070B";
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
      const text = compact ? (b.direction === "BUY" ? "BUY" : "SELL") : b.text;
      out.push({ x, y, up: b.direction === "BUY", text, fill: b.fill });
    }
    return out;
  }
}
