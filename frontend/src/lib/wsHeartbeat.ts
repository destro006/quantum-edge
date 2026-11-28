"use client";

/**
 * Bidirectional 15s WebSocket Heartbeat + <150ms Mobile Wake-Up & Foldable Resize Auto-Recovery.
 * Eliminates zombie half-open sockets when Android/iOS screens wake up or Honor Magic V2 unfolds.
 */
export interface WsWakeRecoveryHandle {
  markRx: () => void;
  dispose: () => void;
}

export function attachWsWakeAndHeartbeat(opts: {
  getWs: () => WebSocket | null;
  reconnectNow: () => void;
  onDeltaSync: () => void;
  pingIntervalMs?: number;
  zombieThresholdMs?: number;
}): WsWakeRecoveryHandle {
  const pingMs = opts.pingIntervalMs ?? 15_000;
  const zombieMs = opts.zombieThresholdMs ?? 6_000;

  let lastRxMs = Date.now();
  let hiddenAtMs = 0;
  let lastDeltaSyncMs = 0;
  let pongWatchdog: ReturnType<typeof setTimeout> | null = null;
  let resizeTimer: ReturnType<typeof setTimeout> | null = null;
  let lastWidth = typeof window !== "undefined" ? window.innerWidth : 0;

  const clearWatchdog = () => {
    if (pongWatchdog) {
      clearTimeout(pongWatchdog);
      pongWatchdog = null;
    }
  };

  const triggerDeltaSyncThrottled = () => {
    const now = Date.now();
    if (now - lastDeltaSyncMs < 800) return;
    lastDeltaSyncMs = now;
    opts.onDeltaSync();
  };

  const sendPingAndArmWatchdog = (requestResync = false) => {
    const ws = opts.getWs();
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      opts.reconnectNow();
      triggerDeltaSyncThrottled();
      return;
    }
    try {
      ws.send(JSON.stringify({ type: "ping", client_ts_ms: Date.now() }));
      if (requestResync) {
        ws.send(JSON.stringify({ type: "resync" }));
      }
    } catch {
      opts.reconnectNow();
      triggerDeltaSyncThrottled();
      return;
    }
    clearWatchdog();
    const sentAt = Date.now();
    pongWatchdog = setTimeout(() => {
      pongWatchdog = null;
      if (lastRxMs < sentAt) {
        opts.reconnectNow();
        triggerDeltaSyncThrottled();
      }
    }, zombieMs);
  };

  const pingInterval = setInterval(() => {
    if (typeof document !== "undefined" && document.visibilityState === "hidden") {
      return;
    }
    sendPingAndArmWatchdog(false);
  }, pingMs);

  const checkWakeHealth = (forceDeltaSync: boolean) => {
    const now = Date.now();
    const ws = opts.getWs();
    const idleMs = now - lastRxMs;
    if (!ws || ws.readyState !== WebSocket.OPEN || idleMs > zombieMs) {
      clearWatchdog();
      opts.reconnectNow();
      triggerDeltaSyncThrottled();
      return;
    }
    sendPingAndArmWatchdog(true);
    if (forceDeltaSync) {
      triggerDeltaSyncThrottled();
    }
  };

  const onVisibilityChange = () => {
    if (document.visibilityState === "hidden") {
      hiddenAtMs = Date.now();
      return;
    }
    const sleptMs = hiddenAtMs > 0 ? Date.now() - hiddenAtMs : 0;
    hiddenAtMs = 0;
    checkWakeHealth(sleptMs > 1500);
  };

  const onFocus = () => checkWakeHealth(false);

  const onOnline = () => {
    clearWatchdog();
    opts.reconnectNow();
    triggerDeltaSyncThrottled();
  };

  const onResize = () => {
    if (typeof window === "undefined") return;
    const w = window.innerWidth;
    // Detect foldable cover <-> inner screen transition (>= 140px width jump)
    if (Math.abs(w - lastWidth) < 140) return;
    lastWidth = w;
    if (resizeTimer) clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      resizeTimer = null;
      checkWakeHealth(false);
    }, 120);
  };

  if (typeof document !== "undefined") {
    document.addEventListener("visibilitychange", onVisibilityChange);
  }
  if (typeof window !== "undefined") {
    window.addEventListener("focus", onFocus);
    window.addEventListener("online", onOnline);
    window.addEventListener("qe:server-url-changed", onOnline);
    window.addEventListener("resize", onResize);
  }

  return {
    markRx: () => {
      lastRxMs = Date.now();
      clearWatchdog();
    },
    dispose: () => {
      clearInterval(pingInterval);
      clearWatchdog();
      if (resizeTimer) clearTimeout(resizeTimer);
      if (typeof document !== "undefined") {
        document.removeEventListener("visibilitychange", onVisibilityChange);
      }
      if (typeof window !== "undefined") {
        window.removeEventListener("focus", onFocus);
        window.removeEventListener("online", onOnline);
        window.removeEventListener("qe:server-url-changed", onOnline);
        window.removeEventListener("resize", onResize);
      }
    },
  };
}
