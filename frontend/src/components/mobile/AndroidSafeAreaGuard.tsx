"use client";

import { useEffect } from "react";

interface NativeInsetsPayload {
  top?: number;
  bottom?: number;
  left?: number;
  right?: number;
  nativeApplied?: boolean;
}

declare global {
  interface Window {
    __QE_SIMULATE_ANDROID_WV__?: boolean;
  }
}

export function AndroidSafeAreaGuard() {
  useEffect(() => {
    const applySafeInsets = () => {
      if (typeof window === "undefined" || typeof document === "undefined") return;
      const root = document.documentElement;
      const ua = navigator.userAgent || "";
      const bridge = (window as unknown as {
        QuantumAndroid?: { getSystemInsetsJson?: () => string };
      }).QuantumAndroid;

      let simQuery = false;
      try {
        simQuery = new URLSearchParams(window.location.search).get("qe_android_wv") === "1";
      } catch {
        simQuery = false;
      }

      const isAndroidWebView =
        Boolean(bridge) ||
        Boolean(window.__QE_SIMULATE_ANDROID_WV__) ||
        simQuery ||
        /; wv\)|QuantumEdgeAndroid/i.test(ua);

      if (!isAndroidWebView) {
        root.style.setProperty("--qe-safe-top", "env(safe-area-inset-top, 0px)");
        root.style.setProperty("--qe-safe-bottom", "env(safe-area-inset-bottom, 0px)");
        root.dataset.qeAndroidSafe = "web";
        return;
      }

      // Query native WindowInsets bridge if available (APK v2.2+)
      if (bridge && typeof bridge.getSystemInsetsJson === "function") {
        try {
          const parsed = JSON.parse(bridge.getSystemInsetsJson()) as NativeInsetsPayload;
          if (parsed && parsed.nativeApplied) {
            root.style.setProperty("--qe-safe-top", "0px");
            root.style.setProperty("--qe-safe-bottom", "0px");
            root.dataset.qeAndroidSafe = "native-applied";
            return;
          }
          if (parsed && typeof parsed.top === "number" && parsed.top > 0) {
            const dpr = Math.max(1, window.devicePixelRatio || 1);
            const topCss = Math.round(parsed.top / dpr);
            const botCss = Math.round((parsed.bottom || 0) / dpr);
            root.style.setProperty("--qe-safe-top", `${Math.max(28, topCss)}px`);
            root.style.setProperty("--qe-safe-bottom", `${Math.max(24, botCss)}px`);
            root.dataset.qeAndroidSafe = "native-css";
            return;
          }
        } catch {
          // Fall through to Live OTA safe fallback
        }
      }

      // Live OTA Fallback for already-installed Android 15/16 Edge-to-Edge WebViews (e.g. Honor Magic V2)
      root.style.setProperty("--qe-safe-top", "max(env(safe-area-inset-top, 0px), 36px)");
      root.style.setProperty("--qe-safe-bottom", "max(env(safe-area-inset-bottom, 0px), 44px)");
      root.dataset.qeAndroidSafe = "ota-guard";
    };

    applySafeInsets();
    window.addEventListener("resize", applySafeInsets);
    window.addEventListener("orientationchange", applySafeInsets);
    window.addEventListener("qe:native-insets-updated", applySafeInsets);
    return () => {
      window.removeEventListener("resize", applySafeInsets);
      window.removeEventListener("orientationchange", applySafeInsets);
      window.removeEventListener("qe:native-insets-updated", applySafeInsets);
    };
  }, []);

  return null;
}
