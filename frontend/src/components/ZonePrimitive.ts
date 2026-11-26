import type {
  ISeriesPrimitive,
  ISeriesPrimitivePaneRenderer,
  ISeriesPrimitivePaneView,
  SeriesAttachedParameter,
  Time,
} from "lightweight-charts";
import type { ChartZoneOverlay } from "@/lib/types";

interface RenderedZone {
  x1: number;
  x2: number;
  y1: number;
  y2: number;
  label: string;
  fill: string;
  stroke: string;
  textColor: string;
}

class ZonePaneRenderer implements ISeriesPrimitivePaneRenderer {
  private zones: RenderedZone[] = [];

  update(zones: RenderedZone[]) {
    this.zones = zones;
  }

  draw(target: { useBitmapCoordinateSpace: (cb: (scope: { context: CanvasRenderingContext2D; horizontalPixelRatio: number; verticalPixelRatio: number; bitmapSize: { width: number; height: number } }) => void) => void }) {
    if (this.zones.length === 0) return;

    target.useBitmapCoordinateSpace(({ context, horizontalPixelRatio, verticalPixelRatio, bitmapSize }) => {
      context.save();
      for (const z of this.zones) {
        const left = Math.max(0, Math.min(z.x1, z.x2) * horizontalPixelRatio);
        const right = Math.min(bitmapSize.width, Math.max(z.x1, z.x2) * horizontalPixelRatio);
        const top = Math.min(z.y1, z.y2) * verticalPixelRatio;
        const height = Math.max(2, Math.abs(z.y2 - z.y1) * verticalPixelRatio);
        const width = Math.max(8, right - left);

        context.fillStyle = z.fill;
        context.fillRect(left, top, width, height);

        context.strokeStyle = z.stroke;
        context.lineWidth = Math.max(1, horizontalPixelRatio * 0.8);
        context.strokeRect(left, top, width, height);

        if (height >= 12 * verticalPixelRatio) {
          context.font = `${Math.round(10 * verticalPixelRatio)}px monospace`;
          context.fillStyle = z.textColor;
          context.fillText(z.label, left + 5 * horizontalPixelRatio, top + 11 * verticalPixelRatio);
        }
      }
      context.restore();
    });
  }
}

class ZonePaneView implements ISeriesPrimitivePaneView {
  private rendererImpl = new ZonePaneRenderer();
  private source: ZonePrimitive;

  constructor(source: ZonePrimitive) {
    this.source = source;
  }

  update() {
    this.rendererImpl.update(this.source.computeRenderedZones());
  }

  renderer(): ISeriesPrimitivePaneRenderer {
    this.update();
    return this.rendererImpl;
  }

  zOrder(): "bottom" | "normal" | "top" {
    return "bottom";
  }
}

export class ZonePrimitive implements ISeriesPrimitive<Time> {
  private zones: ChartZoneOverlay[] = [];
  private attachedParam: SeriesAttachedParameter<Time> | null = null;
  private paneView = new ZonePaneView(this);

  setZones(zones: ChartZoneOverlay[]) {
    this.zones = zones;
    this.attachedParam?.requestUpdate();
  }

  attached(param: SeriesAttachedParameter<Time>) {
    this.attachedParam = param;
  }

  detached() {
    this.attachedParam = null;
  }

  updateAllViews() {
    this.paneView.update();
  }

  paneViews() {
    return [this.paneView];
  }

  computeRenderedZones(): RenderedZone[] {
    if (!this.attachedParam || this.zones.length === 0) return [];
    const { chart, series } = this.attachedParam;
    const ts = chart.timeScale();
    const out: RenderedZone[] = [];

    for (const z of this.zones) {
      const x1 = ts.timeToCoordinate(z.start_time as unknown as Time);
      const x2 = ts.timeToCoordinate(z.end_time as unknown as Time);
      const y1 = series.priceToCoordinate(z.high);
      const y2 = series.priceToCoordinate(z.low);
      if (x1 === null || x2 === null || y1 === null || y2 === null) continue;

      const isBull = z.kind === "OB_BULL" || z.kind === "FVG_BULL";
      const isOB = z.kind === "OB_BULL" || z.kind === "OB_BEAR";

      const fill = isOB
        ? isBull
          ? "rgba(0, 200, 150, 0.14)"
          : "rgba(242, 73, 92, 0.14)"
        : isBull
          ? "rgba(212, 168, 75, 0.13)"
          : "rgba(96, 165, 250, 0.13)";
      const stroke = isOB
        ? isBull
          ? "rgba(0, 200, 150, 0.55)"
          : "rgba(242, 73, 92, 0.55)"
        : isBull
          ? "rgba(212, 168, 75, 0.55)"
          : "rgba(96, 165, 250, 0.55)";
      const textColor = isOB ? (isBull ? "#00C896" : "#F2495C") : isBull ? "#D4A84B" : "#60A5FA";

      out.push({ x1, x2, y1, y2, label: z.label, fill, stroke, textColor });
    }
    return out;
  }
}
