"use client";

import { getApiBase, isNativeAndroidRuntime } from "@/lib/api";

export interface MemberUser {
  id: string;
  username: string;
  display_name: string;
  email?: string | null;
  role: "user" | "admin";
  is_admin: boolean;
  plan_tier: "free" | "pro" | "vip";
  plan_label_tr: string;
  badge_tr: string;
  initials: string;
}

export interface MeResponse {
  ok: boolean;
  auth_required?: boolean;
  user?: MemberUser;
  message_tr?: string;
  free_note_tr?: string;
}

export interface OAuthProvider {
  id: string;
  label_tr: string;
  available: boolean;
  redirect_available?: boolean;
  gis_available?: boolean;
  client_id?: string | null;
  notice_tr: string | null;
}

export interface AdminMember extends MemberUser {
  is_active: boolean;
  created_at: number;
  last_login_at: number | null;
  active_sessions: number;
  providers: string[];
  has_password: boolean;
}

const TOKEN_KEY = "qe_auth_token_v1";
export const AUTH_REQUIRED_EVENT = "qe-auth-required";

/** Bearer tokens are kept only where the httpOnly cookie cannot travel (Android app / cross-origin API). */
function tokenNeeded(): boolean {
  if (typeof window === "undefined") return false;
  return isNativeAndroidRuntime() || getApiBase() !== "";
}

export function getAuthToken(): string {
  if (typeof window === "undefined") return "";
  try {
    return window.localStorage.getItem(TOKEN_KEY) || "";
  } catch {
    return "";
  }
}

export function setAuthToken(token: string | null): void {
  if (typeof window === "undefined") return;
  try {
    if (token && tokenNeeded()) window.localStorage.setItem(TOKEN_KEY, token);
    else window.localStorage.removeItem(TOKEN_KEY);
  } catch {
    // storage disabled
  }
}

function isApiUrl(url: string): boolean {
  const base = getApiBase();
  if (url.startsWith("/api/")) return true;
  return base !== "" && url.startsWith(`${base}/api/`);
}

let installed = false;

/** Adds the member credentials to every API call and reports an expired session once. */
export function installAuthFetch(): void {
  if (installed || typeof window === "undefined") return;
  installed = true;
  const orig = window.fetch.bind(window);
  window.fetch = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
    if (!isApiUrl(url)) return orig(input, init);
    const headers = new Headers(init?.headers || (typeof input !== "string" && !(input instanceof URL) ? input.headers : undefined));
    const tok = getAuthToken();
    if (tok && !headers.has("Authorization")) headers.set("Authorization", `Bearer ${tok}`);
    const res = await orig(input, { ...init, headers, credentials: getApiBase() ? "include" : "same-origin" });
    if (res.status === 401 && !url.includes("/api/auth/")) {
      window.dispatchEvent(new CustomEvent(AUTH_REQUIRED_EVENT));
    }
    return res;
  };
}

/** Appends the session token to the WebSocket URL when a cookie cannot be sent (Android / cross-origin). */
export function withWsToken(url: string): string {
  const tok = getAuthToken();
  if (!tok) return url;
  return `${url}${url.includes("?") ? "&" : "?"}token=${encodeURIComponent(tok)}`;
}

async function call<T>(path: string, init?: RequestInit): Promise<{ status: number; data: T }> {
  const res = await fetch(`${getApiBase()}${path}`, {
    cache: "no-store",
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
  });
  let data: T;
  try {
    data = (await res.json()) as T;
  } catch {
    data = {} as T;
  }
  return { status: res.status, data };
}

export const authApi = {
  me: () => call<MeResponse>("/api/auth/me"),
  providers: () => call<{ providers: OAuthProvider[]; free_note_tr: string }>("/api/auth/oauth/providers"),
  login: (identifier: string, password: string) =>
    call<{ ok: boolean; user?: MemberUser; token?: string; message_tr?: string }>("/api/auth/login", {
      method: "POST",
      body: JSON.stringify({ identifier, password }),
    }),
  register: (username: string, password: string, email?: string) =>
    call<{ ok: boolean; user?: MemberUser; token?: string; message_tr?: string }>("/api/auth/register", {
      method: "POST",
      body: JSON.stringify({ username, password, email: email || null }),
    }),
  logout: () => call<{ ok: boolean }>("/api/auth/logout", { method: "POST" }),
  googleCredential: (credential: string) =>
    call<{ ok: boolean; user?: MemberUser; token?: string; message_tr?: string }>("/api/auth/oauth/google/credential", {
      method: "POST",
      body: JSON.stringify({ credential }),
    }),
  adminUsers: () => call<{ ok: boolean; users?: AdminMember[]; count?: number; message_tr?: string }>("/api/admin/users"),
  adminPatchUser: (id: string, patch: { is_active?: boolean; role?: string; plan_tier?: string }) =>
    call<{ ok: boolean; user?: AdminMember; message_tr?: string }>(`/api/admin/users/${encodeURIComponent(id)}`, {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),
  adminDeleteUser: (id: string) =>
    call<{ ok: boolean; message_tr?: string }>(`/api/admin/users/${encodeURIComponent(id)}`, { method: "DELETE" }),
  dailyAccuracy: () => call<DailyAccuracyReport>("/api/nova/daily-accuracy-report"),
  dailyAccuracyRun: () => call<{ ok: boolean; running?: boolean; message_tr?: string }>("/api/nova/daily-accuracy-run", { method: "POST" }),
  googleStartUrl: () => `${getApiBase()}/api/auth/oauth/google/start`,
};

export const AUTH_NOTICE_TR: Record<string, string> = {
  google_unavailable: "Google ile giriş henüz yapılandırılmadı. Şimdilik kullanıcı adı ve şifre ile hızlıca üye olabilirsiniz.",
  oauth_cancelled: "Google ile giriş iptal edildi.",
  oauth_state_invalid: "Güvenlik doğrulaması süresi doldu. Lütfen Google ile girişi yeniden başlatın.",
  oauth_failed: "Google ile bağlantı kurulamadı. Lütfen tekrar deneyin.",
  oauth_email_unverified: "Google hesabınızın e-posta adresi doğrulanmamış.",
  oauth_inactive: "Bu üyelik devre dışı bırakılmış.",
  oauth_ok: "Google ile giriş başarılı. Hoş geldiniz!",
  oauth_audience_mismatch: "Google oturumu bu uygulama için verilmemiş. Lütfen tekrar deneyin.",
  oauth_token_expired: "Google oturumunun süresi doldu. Lütfen tekrar deneyin.",
};

export interface DailyWindowStats {
  count: number;
  win_rate_pct: number;
  profit_factor: number;
  net_r: number;
  avg_win_r: number;
  avg_loss_r: number;
}

export interface DailyAccuracyCell {
  cell: string;
  symbol: string;
  timeframe: string;
  status: string;
  fed: boolean;
  stats: {
    status_tr?: string;
    status_basis?: string;
    "24s"?: DailyWindowStats;
    "7g"?: DailyWindowStats;
    "30g"?: DailyWindowStats;
    oos_tum?: DailyWindowStats;
    active_engine?: string;
    active_engine_tr?: string;
  };
}

export interface DailyAccuracyReport {
  ok: boolean;
  running?: boolean;
  next_run_ts?: number;
  run?: { run_id: number; started_ts: number; finished_ts: number | null; day_tsi: string; trigger: string } | null;
  summary?: {
    cells?: number;
    status_counts?: Record<string, number>;
    fed_cells?: string[];
    promotions?: { cell: string; kind: string }[];
    secs?: number;
    engine_counts?: Record<string, number>;
  } | null;
  cells?: DailyAccuracyCell[];
  message_tr?: string;
}

export const GOOGLE_WEBVIEW_HELP_TR =
  "Google, uygulama içi tarayıcıda (Android WebView) girişe güvenlik nedeniyle izin vermiyor. " +
  "Uygulamada kullanıcı adı / şifre ile giriş yapabilir veya Quantum Edge'i Chrome'da açıp Google ile bağlanabilirsiniz.";
