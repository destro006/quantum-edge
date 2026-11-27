import type { Locale } from "@/lib/i18n";

let activeLocale: Locale = "tr";

export function setApiLocale(locale: Locale): void {
  activeLocale = locale;
}

export function getApiLocale(): Locale {
  return activeLocale;
}

export function getApiBase(): string {
  const configured = (process.env.NEXT_PUBLIC_API_URL || process.env.NEXT_PUBLIC_API_BASE || "").trim();
  if (configured) {
    return configured.replace(/\/+$/, "");
  }
  if (typeof window !== "undefined") {
    const { hostname, port } = window.location;
    if ((hostname === "localhost" || hostname === "127.0.0.1") && port === "3000") {
      return "http://127.0.0.1:8000";
    }
    return "";
  }
  return "http://127.0.0.1:8000";
}

export function getWsBase(): string {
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
    const { protocol, host, hostname, port } = window.location;
    if ((hostname === "localhost" || hostname === "127.0.0.1") && port === "3000") {
      return "ws://127.0.0.1:8000/ws/stream";
    }
    const wsProto = protocol === "https:" ? "wss:" : "ws:";
    return `${wsProto}//${host}/ws/stream`;
  }
  return "ws://127.0.0.1:8000/ws/stream";
}

function appendLocale(path: string): string {
  if (path.includes("locale=")) return path;
  const sep = path.includes("?") ? "&" : "?";
  return `${path}${sep}locale=${activeLocale}`;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const url = `${getApiBase()}${appendLocale(path)}`;
  const res = await fetch(url, {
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
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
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
