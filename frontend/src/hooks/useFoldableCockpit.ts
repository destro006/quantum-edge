"use client";

import { useEffect, useState } from "react";

export interface FoldableCockpitState {
  /** True on unfolded inner screens (e.g. Honor Magic V2 ~820x880, Galaxy Z Fold, compact tablets 700-1120px) */
  isFoldableUnfolded: boolean;
  /** True on narrow folded cover screens (e.g. Magic V2 21:9 cover ~380x860) or phones (<700px) */
  isCompactPhone: boolean;
  /** Phone held sideways (short viewport, wider than tall, e.g. ~850x390) */
  isLandscapePhone: boolean;
  viewportWidth: number;
  viewportHeight: number;
}

const SSR_DEFAULT_STATE: FoldableCockpitState = {
  isFoldableUnfolded: false,
  isCompactPhone: false,
  isLandscapePhone: false,
  viewportWidth: 1280,
  viewportHeight: 800,
};

function measureViewport(): FoldableCockpitState {
  if (typeof window === "undefined") {
    return SSR_DEFAULT_STATE;
  }
  const w = window.innerWidth;
  const h = window.innerHeight;
  const isFoldableUnfolded = w >= 700 && w <= 1120 && h >= 580;
  const isCompactPhone = w < 700;
  const isLandscapePhone = h < 520 && w > h;
  return {
    isFoldableUnfolded,
    isCompactPhone,
    isLandscapePhone,
    viewportWidth: w,
    viewportHeight: h,
  };
}

export function useFoldableCockpit(): FoldableCockpitState {
  const [state, setState] = useState<FoldableCockpitState>(SSR_DEFAULT_STATE);

  useEffect(() => {
    const onResize = () => {
      const next = measureViewport();
      setState((prev) =>
        prev.isFoldableUnfolded === next.isFoldableUnfolded &&
        prev.isCompactPhone === next.isCompactPhone &&
        prev.isLandscapePhone === next.isLandscapePhone &&
        Math.abs(prev.viewportWidth - next.viewportWidth) < 4
          ? prev
          : next
      );
    };
    onResize();
    window.addEventListener("resize", onResize);
    window.addEventListener("orientationchange", onResize);
    return () => {
      window.removeEventListener("resize", onResize);
      window.removeEventListener("orientationchange", onResize);
    };
  }, []);

  return state;
}
