"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { getApiBase, isNativeAndroidRuntime } from "@/lib/api";
import {
  AUTH_NOTICE_TR,
  GOOGLE_WEBVIEW_HELP_TR,
  authApi,
  setAuthToken,
  type MemberUser,
  type OAuthProvider,
} from "@/lib/auth";

export type AuthTab = "login" | "register";
export const FREE_NOTE_TR = "Şu anda tüm üyelik özellikleri ücretsiz ve sınırsızdır";

/**
 * Sign-in / sign-up form shared by the top popup (AuthModal) and the AI panels (InlineAiAuthGate).
 * Signs in without a page reload: the caller receives the member and the terminal keeps its pair and timeframe.
 */
export function AuthForm({
  initialTab = "login",
  notice,
  compact = false,
  onSignedIn,
}: {
  initialTab?: AuthTab;
  notice?: string | null;
  compact?: boolean;
  onSignedIn: (u: MemberUser) => void;
}) {
  const [tab, setTab] = useState<AuthTab>(initialTab);
  const [identifier, setIdentifier] = useState("");
  const [username, setUsername] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [google, setGoogle] = useState<OAuthProvider | null>(null);
  const [banner, setBanner] = useState<string | null>(null);

  useEffect(() => setTab(initialTab), [initialTab]);

  useEffect(() => {
    authApi
      .providers()
      .then(({ data }) => setGoogle((data.providers || []).find((p) => p.id === "google") || null))
      .catch(() => setGoogle(null));
  }, []);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const { status, data } =
        tab === "login" ? await authApi.login(identifier, password) : await authApi.register(username, password, email);
      if (status === 200 && data.ok && data.user) {
        setAuthToken(data.token || null);
        onSignedIn(data.user);
      } else {
        setError(data.message_tr || "İşlem tamamlanamadı. Lütfen tekrar deneyin.");
      }
    } catch {
      setError("Sunucuya ulaşılamadı. İnternet bağlantınızı kontrol edin.");
    } finally {
      setBusy(false);
    }
  };

  const native = typeof window !== "undefined" && isNativeAndroidRuntime();
  const gisReady = !native && !!google?.gis_available && !!google?.client_id;

  const onCredential = useCallback(
    async (credential: string) => {
      setBusy(true);
      setError(null);
      try {
        const { status, data } = await authApi.googleCredential(credential);
        if (status === 200 && data.ok && data.user) {
          setAuthToken(data.token || null);
          onSignedIn(data.user);
        } else {
          setError(data.message_tr || "Google ile giriş tamamlanamadı. Lütfen tekrar deneyin.");
        }
      } catch {
        setError("Sunucuya ulaşılamadı. İnternet bağlantınızı kontrol edin.");
      } finally {
        setBusy(false);
      }
    },
    [onSignedIn],
  );

  const onGoogle = () => {
    if (native) {
      // Google blocks sign-in inside embedded WebViews (403 disallowed_useragent): explain and offer the browser.
      setBanner(GOOGLE_WEBVIEW_HELP_TR);
      return;
    }
    if (google?.redirect_available) {
      window.location.href = authApi.googleStartUrl();
    } else if (gisReady) {
      setBanner("Google penceresi açılmadıysa yukarıdaki Google düğmesine dokunun.");
    } else {
      setBanner(google?.notice_tr || AUTH_NOTICE_TR.google_unavailable);
    }
  };

  const h = compact ? "h-10" : "h-11";
  const input = `w-full ${h} px-3 rounded-lg bg-[#0B0F17]/80 border border-[#243044] text-ink text-sm placeholder:text-muted focus:outline-none focus:border-gold`;

  return (
    <div className="space-y-3" data-testid="auth-form">
      <div className="grid grid-cols-2 gap-1 p-1 rounded-xl bg-[#080B0F]/80 border border-[#243044] text-sm font-semibold">
        <button
          type="button"
          data-testid="auth-tab-login"
          onClick={() => { setTab("login"); setError(null); }}
          className={`h-9 rounded-lg ${tab === "login" ? "bg-[#151C26] text-gold" : "text-muted hover:text-ink"}`}
        >
          Giriş Yap
        </button>
        <button
          type="button"
          data-testid="auth-tab-register"
          onClick={() => { setTab("register"); setError(null); }}
          className={`h-9 rounded-lg ${tab === "register" ? "bg-[#151C26] text-gold" : "text-muted hover:text-ink"}`}
        >
          Hızlı Kayıt Ol
        </button>
      </div>
      <form onSubmit={submit} className="space-y-2.5">
        {tab === "login" ? (
          <input
            data-testid="auth-identifier"
            className={input}
            placeholder="Kullanıcı Adı veya E-posta"
            autoComplete="username"
            value={identifier}
            onChange={(e) => setIdentifier(e.target.value)}
            required
          />
        ) : (
          <>
            <input
              data-testid="auth-username"
              className={input}
              placeholder="Kullanıcı Adı"
              autoComplete="username"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              required
            />
            <input
              data-testid="auth-email"
              className={input}
              placeholder="E-posta (isteğe bağlı)"
              type="email"
              autoComplete="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
            />
          </>
        )}
        <input
          data-testid="auth-password"
          className={input}
          placeholder="Şifre"
          type="password"
          autoComplete={tab === "login" ? "current-password" : "new-password"}
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          required
        />
        {error && <div className="text-xs text-short" data-testid="auth-error">{error}</div>}
        <button
          type="submit"
          data-testid="auth-submit"
          disabled={busy}
          className={`w-full ${h} rounded-lg bg-gold text-[#080B0F] font-bold text-sm disabled:opacity-60 shadow-[0_0_18px_rgba(212,175,55,0.35)]`}
        >
          {busy ? "Lütfen bekleyin…" : tab === "login" ? "Giriş Yap" : "Ücretsiz Kayıt Ol"}
        </button>
      </form>
      {banner && (
        <div
          role="alert"
          data-testid="auth-google-banner"
          className="rounded-lg bg-[#FBBF24] text-[#111827] text-[13px] font-semibold leading-snug px-3 py-2.5 border-2 border-[#F59E0B]"
        >
          {banner}
          {native && (
            <button
              type="button"
              data-testid="auth-open-browser"
              onClick={() => window.open(getApiBase() || window.location.origin, "_blank")}
              className="mt-2 block w-full h-9 rounded-md bg-[#111827] text-[#FBBF24] text-xs font-bold"
            >
              Chrome / Tarayıcıda Aç
            </button>
          )}
        </div>
      )}
      {gisReady && <GoogleGisButton clientId={String(google?.client_id)} onCredential={onCredential} onError={setBanner} />}
      <button
        type="button"
        data-testid="auth-google"
        onClick={onGoogle}
        className={`w-full ${h} rounded-lg border border-[#243044] bg-[#0B0F17]/80 text-sm font-semibold text-ink hover:border-gold`}
      >
        Google ile Bağlan
      </button>
      {notice && <div className="text-xs text-[#38BDF8] leading-snug" data-testid="auth-notice">{notice}</div>}
      <div className="text-[11px] text-long text-center" data-testid="auth-free-note">{FREE_NOTE_TR}</div>
    </div>
  );
}

interface GisApi {
  accounts: {
    id: {
      initialize: (cfg: Record<string, unknown>) => void;
      renderButton: (el: HTMLElement, opts: Record<string, unknown>) => void;
    };
  };
}

let gisScript: Promise<GisApi> | null = null;

function loadGis(): Promise<GisApi> {
  if (gisScript) return gisScript;
  gisScript = new Promise<GisApi>((resolve, reject) => {
    const w = window as unknown as { google?: GisApi };
    if (w.google?.accounts?.id) return resolve(w.google);
    const el = document.createElement("script");
    el.src = "https://accounts.google.com/gsi/client";
    el.async = true;
    el.defer = true;
    el.onload = () => (w.google?.accounts?.id ? resolve(w.google) : reject(new Error("gis")));
    el.onerror = () => {
      gisScript = null;
      reject(new Error("gis"));
    };
    document.head.appendChild(el);
  });
  return gisScript;
}

/** Google Identity Services button (popup); the ID token is verified by the backend against GOOGLE_CLIENT_ID. */
function GoogleGisButton({
  clientId,
  onCredential,
  onError,
}: {
  clientId: string;
  onCredential: (credential: string) => void;
  onError: (msg: string) => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    let alive = true;
    loadGis()
      .then((g) => {
        if (!alive || !ref.current) return;
        g.accounts.id.initialize({
          client_id: clientId,
          ux_mode: "popup",
          auto_select: false,
          cancel_on_tap_outside: true,
          callback: (resp: { credential?: string }) => {
            if (resp?.credential) onCredential(resp.credential);
          },
        });
        g.accounts.id.renderButton(ref.current, {
          theme: "filled_black",
          size: "large",
          shape: "pill",
          text: "continue_with",
          locale: "tr",
          width: Math.min(340, ref.current.clientWidth || 320),
        });
      })
      .catch(() => onError("Google giriş servisi yüklenemedi. Reklam engelleyiciyi kapatıp tekrar deneyin veya kullanıcı adı ile giriş yapın."));
    return () => {
      alive = false;
    };
  }, [clientId, onCredential, onError]);
  return <div ref={ref} data-testid="auth-google-gis" className="flex justify-center min-h-[44px]" />;
}
