import type { Locale } from "@/lib/i18n";

export const DEFAULT_PRODUCTION_BACKEND = "https://quantum-edge-terminal-production.up.railway.app";
export const APK_DIRECT_DOWNLOAD_URL =
  "https://quantum-edge-terminal-production.up.railway.app/api/mobile/QuantumEdge-Android-Universal.apk";
export const SERVER_URL_STORAGE_KEY = "qe_android_server_url_v1";

let activeLocale: Locale = "tr";

export interface QuantumAndroidBridge {
  setServerUrl?: (url: string) => void;
  getServerUrl?: () => string;
  setMonitoringEnabled?: (enabled: boolean) => void;
  isMonitoringEnabled?: () => boolean;
  setSignalAlertsEnabled?: (enabled: boolean) => void;
  setTradeAlertsEnabled?: (enabled: boolean) => void;
  setAlertCooldownMinutes?: (minutes: number) => void;
  getAlertCooldownMinutes?: () => number;
  clearActiveNotifications?: () => void;
  setKeepScreenOn?: (enabled: boolean) => void;
  triggerHaptic?: (type: string) => void;
  getAppVersion?: () => string;
  getCoreVersion?: () => number;
  installCoreUpdate?: (apkUrl: string) => void;
}

export function getNativeAndroidBridge(): QuantumAndroidBridge | null {
  if (typeof window === "undefined") return null;
  const w = window as unknown as { QuantumAndroid?: QuantumAndroidBridge };
  return w.QuantumAndroid ?? null;
}

export function isNativeAndroidRuntime(): boolean {
  if (typeof window === "undefined") return false;
  const w = window as unknown as {
    QuantumAndroid?: QuantumAndroidBridge;
    Capacitor?: { isNativePlatform?: () => boolean; getPlatform?: () => string };
  };
  if (w.QuantumAndroid) return true;
  if (w.Capacitor?.isNativePlatform?.()) return true;
  const { protocol, hostname, port } = window.location;
  if (protocol === "capacitor:" || protocol === "file:") return true;
  // Capacitor 6 Android WebViewAssetLoader serves bundled assets from https://localhost (empty port)
  if (hostname === "localhost" && port === "") return true;
  return false;
}

export function sanitizeServerUrl(raw: string): string {
  const trimmed = (raw || "").trim().replace(/\/+$/, "");
  if (!trimmed) return "";
  if (!/^https?:\/\//i.test(trimmed)) {
    return `https://${trimmed}`;
  }
  return trimmed;
}

export function getSavedServerUrl(): string {
  if (typeof window === "undefined") return "";
  try {
    const fromLocal = window.localStorage.getItem(SERVER_URL_STORAGE_KEY);
    if (fromLocal && fromLocal.trim()) return sanitizeServerUrl(fromLocal);
    const bridgeUrl = getNativeAndroidBridge()?.getServerUrl?.();
    if (bridgeUrl && bridgeUrl.trim()) return sanitizeServerUrl(bridgeUrl);
  } catch {
    // ignore storage errors
  }
  return "";
}

export function setSavedServerUrl(url: string): string {
  const clean = sanitizeServerUrl(url);
  if (typeof window !== "undefined") {
    try {
      if (clean) {
        window.localStorage.setItem(SERVER_URL_STORAGE_KEY, clean);
      } else {
        window.localStorage.removeItem(SERVER_URL_STORAGE_KEY);
      }
    } catch {
      // ignore
    }
    const effective = clean || DEFAULT_PRODUCTION_BACKEND;
    try {
      getNativeAndroidBridge()?.setServerUrl?.(effective);
    } catch {
      // ignore
    }
    window.dispatchEvent(new CustomEvent("qe:server-url-changed", { detail: { url: clean } }));
  }
  return clean;
}

export function setApiLocale(locale: Locale): void {
  activeLocale = locale;
}

export function getApiLocale(): Locale {
  return activeLocale;
}

export function getApiBase(): string {
  if (typeof window !== "undefined") {
    const savedOverride = getSavedServerUrl();
    if (savedOverride) {
      return savedOverride;
    }
  }
  const configured = (process.env.NEXT_PUBLIC_API_URL || process.env.NEXT_PUBLIC_API_BASE || "").trim();
  if (configured) {
    return configured.replace(/\/+$/, "");
  }
  if (typeof window !== "undefined") {
    if (isNativeAndroidRuntime()) {
      return DEFAULT_PRODUCTION_BACKEND;
    }
    const { hostname, port } = window.location;
    if ((hostname === "localhost" || hostname === "127.0.0.1") && port === "3000") {
      return "http://127.0.0.1:8000";
    }
    return "";
  }
  return "http://127.0.0.1:8000";
}

/** Live stream URL; carries the member token only where the session cookie cannot travel (Android / cross-origin). */
export function getWsBase(): string {
  const raw = rawWsBase();
  if (typeof window === "undefined") return raw;
  let tok = "";
  try {
    tok = window.localStorage.getItem("qe_auth_token_v1") || "";
  } catch {
    tok = "";
  }
  return tok ? `${raw}${raw.includes("?") ? "&" : "?"}token=${encodeURIComponent(tok)}` : raw;
}

function rawWsBase(): string {
  if (typeof window !== "undefined") {
    const savedOverride = getSavedServerUrl();
    if (savedOverride) {
      const wsOverride = savedOverride.replace(/^https:/i, "wss:").replace(/^http:/i, "ws:");
      return `${wsOverride}/ws/stream`;
    }
  }
  const configuredWs = (process.env.NEXT_PUBLIC_WS_URL || process.env.NEXT_PUBLIC_WS_BASE || "").trim();
  if (configuredWs) {
    const cleaned = configuredWs.replace(/\/+$/, "");
    return cleaned.endsWith("/ws/stream") ? cleaned : `${cleaned}/ws/stream`;
  }
  const configuredApi = (process.env.NEXT_PUBLIC_API_URL || process.env.NEXT_PUBLIC_API_BASE || "").trim();
  if (configuredApi) {
    const cleaned = configuredApi.replace(/\/+$/, "");
    const wsUrl = cleaned.replace(/^https:/i, "wss:").replace(/^http:/i, "ws:");
    return `${wsUrl}/ws/stream`;
  }
  if (typeof window !== "undefined") {
    if (isNativeAndroidRuntime()) {
      const wsProd = DEFAULT_PRODUCTION_BACKEND.replace(/^https:/i, "wss:").replace(/^http:/i, "ws:");
      return `${wsProd}/ws/stream`;
    }
    const { protocol, host, hostname, port } = window.location;
    if ((hostname === "localhost" || hostname === "127.0.0.1") && port === "3000") {
      return "ws://127.0.0.1:8000/ws/stream";
    }
    const wsProto = protocol === "https:" ? "wss:" : "ws:";
    return `${wsProto}//${host}/ws/stream`;
  }
  return "ws://127.0.0.1:8000/ws/stream";
}

export function computeReconnectDelayMs(attempt: number): number {
  const safeAttempt = Math.max(0, Math.min(10, attempt));
  return Math.min(15000, Math.round(1200 * Math.pow(1.6, safeAttempt)));
}

function appendLocale(path: string): string {
  if (path.includes("locale=")) return path;
  const sep = path.includes("?") ? "&" : "?";
  return `${path}${sep}locale=${activeLocale}`;
}

export interface RealBrokerRequiredErrorShape extends Error {
  code?: string;
  message_tr?: string;
  order_draft?: Record<string, unknown>;
  status?: number;
}

export function isRealBrokerRequiredError(err: unknown): err is RealBrokerRequiredErrorShape {
  return (
    err instanceof Error &&
    ((err as RealBrokerRequiredErrorShape).code === "REAL_BROKER_REQUIRED" ||
      err.message.includes("REAL_BROKER_REQUIRED"))
  );
}

const TRANSIENT_GATEWAY_STATUSES = new Set([502, 503, 504]);
const SILENT_RETRY_BACKOFF_MS = [500, 1200, 2500] as const;
let _hadTransientGatewayIssue = false;

function sleepMs(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * Resilient fetch wrapper that silently absorbs transient rolling-deploy / watchdog
 * restarts (`HTTP 502 / 503 / 504` and network `TypeError: Failed to fetch`) with up
 * to 3 automatic retries (`500ms -> 1200ms -> 2500ms`) BEFORE surfacing any error.
 * Emits `qe:api-recovered` the moment connectivity recovers so stale banners clear.
 */
export async function fetchWithSilentRetry(
  url: string,
  init?: RequestInit,
  maxRetries: number = SILENT_RETRY_BACKOFF_MS.length
): Promise<Response> {
  let lastNetworkErr: unknown = null;
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      const res = await fetch(url, init);
      if (TRANSIENT_GATEWAY_STATUSES.has(res.status)) {
        _hadTransientGatewayIssue = true;
        if (attempt < maxRetries) {
          const delay = SILENT_RETRY_BACKOFF_MS[Math.min(attempt, SILENT_RETRY_BACKOFF_MS.length - 1)];
          await sleepMs(delay);
          continue;
        }
        return res;
      }
      if (res.ok && _hadTransientGatewayIssue) {
        _hadTransientGatewayIssue = false;
        if (typeof window !== "undefined") {
          window.dispatchEvent(new CustomEvent("qe:api-recovered"));
        }
      }
      return res;
    } catch (err) {
      lastNetworkErr = err;
      _hadTransientGatewayIssue = true;
      if (attempt < maxRetries) {
        const delay = SILENT_RETRY_BACKOFF_MS[Math.min(attempt, SILENT_RETRY_BACKOFF_MS.length - 1)];
        await sleepMs(delay);
        continue;
      }
      throw err;
    }
  }
  throw lastNetworkErr instanceof Error ? lastNetworkErr : new Error("Network request failed");
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const url = `${getApiBase()}${appendLocale(path)}`;
  const res = await fetchWithSilentRetry(url, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      "X-Locale": activeLocale,
      ...(init?.headers || {}),
    },
    cache: "no-store",
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    let errBody: Record<string, unknown> = {};
    try {
      errBody = (await res.json()) as Record<string, unknown>;
      const rawDetail = errBody.detail ?? errBody.message_tr;
      if (typeof rawDetail === "string" && rawDetail.trim()) {
        detail = rawDetail;
      } else if (rawDetail && typeof rawDetail === "object") {
        const nested = rawDetail as Record<string, unknown>;
        if (typeof nested.message_tr === "string") detail = nested.message_tr;
      }
    } catch {
      // ignore
    }
    const richErr = new Error(detail) as RealBrokerRequiredErrorShape;
    richErr.status = res.status;
    if (typeof errBody.code === "string") richErr.code = errBody.code;
    if (typeof errBody.message_tr === "string") richErr.message_tr = errBody.message_tr;
    if (errBody.order_draft && typeof errBody.order_draft === "object") {
      richErr.order_draft = errBody.order_draft as Record<string, unknown>;
    }
    throw richErr;
  }
  return res.json() as Promise<T>;
}

export const api = {
  get: <T>(path: string) => request<T>(path),
  post: <T>(path: string, body?: unknown) =>
    request<T>(path, { method: "POST", body: body ? JSON.stringify(body) : undefined }),
  put: <T>(path: string, body?: unknown) =>
    request<T>(path, { method: "PUT", body: body ? JSON.stringify(body) : undefined }),
  patch: <T>(path: string, body?: unknown) =>
    request<T>(path, { method: "PATCH", body: body ? JSON.stringify(body) : undefined }),
  del: <T>(path: string) => request<T>(path, { method: "DELETE" }),
};
