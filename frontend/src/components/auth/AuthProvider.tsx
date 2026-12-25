"use client";

import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import { usePathname, useRouter } from "next/navigation";
import { AUTH_NOTICE_TR, AUTH_REQUIRED_EVENT, authApi, installAuthFetch, setAuthToken, type MemberUser } from "@/lib/auth";
import { startWorkspaceSync, stopWorkspaceSync } from "@/lib/workspaceSync";
import { AuthModal } from "@/components/auth/AuthModal";
import { GuestWelcomeStrip } from "@/components/auth/GuestWelcomeStrip";
import type { AuthTab } from "@/components/auth/AuthForm";

export type AuthStatus = "loading" | "in" | "out";

interface AuthCtx {
  user: MemberUser | null;
  isAdmin: boolean;
  /** true while nobody is signed in (also during the first session check) */
  isGuest: boolean;
  status: AuthStatus;
  authRequired: boolean;
  logout: () => Promise<void>;
  /** Opens the glassmorphism sign-in / sign-up popup without leaving the page. */
  openAuth: (tab?: AuthTab, reason?: string) => void;
  /** Completes an in-place sign-in (popup or the AI panels' embedded form). */
  signedIn: (u: MemberUser) => void;
}

const noop = () => undefined;
const Ctx = createContext<AuthCtx>({
  user: null,
  isAdmin: false,
  isGuest: true,
  status: "loading",
  authRequired: true,
  logout: async () => undefined,
  openAuth: noop,
  signedIn: noop,
});

export function useAuth(): AuthCtx {
  return useContext(Ctx);
}

export function useIsAdmin(): boolean {
  return useContext(Ctx).isAdmin;
}

const ADMIN_PATHS = ["/test"];
export const AUTH_OPEN_EVENT = "qe-auth-open";

/** Opens the auth popup from code that cannot use the hook (plain functions, stores). */
export function requestAuthPopup(tab: AuthTab = "register", reason?: string): void {
  if (typeof window !== "undefined") window.dispatchEvent(new CustomEvent(AUTH_OPEN_EVENT, { detail: { tab, reason } }));
}

if (typeof window !== "undefined") installAuthFetch();

/**
 * V11 open terminal: guests use the live terminal right away (server-side redacted, read-only). Membership is
 * offered through the top bar buttons, the popup and the AI panels' embedded form; there is no full-screen wall.
 */
export function AuthProvider({ children }: { children: React.ReactNode }) {
  const pathname = usePathname() || "/";
  const router = useRouter();
  const [state, setState] = useState<AuthStatus>("loading");
  const [user, setUser] = useState<MemberUser | null>(null);
  const [authRequired, setAuthRequired] = useState(true);
  const [notice, setNotice] = useState<string | null>(null);
  const [modal, setModal] = useState<{ tab: AuthTab; reason?: string } | null>(null);

  const refresh = useCallback(async () => {
    try {
      const { status, data } = await authApi.me();
      if (status === 200 && data.ok && data.user) {
        setUser(data.user);
        setAuthRequired(data.auth_required !== false);
        setState("in");
        return;
      }
    } catch {
      // network failure: continue as a guest, the member can sign in from the top bar
    }
    setUser(null);
    setState("out");
  }, []);

  useEffect(() => {
    void refresh();
    if (typeof window !== "undefined") {
      const q = new URLSearchParams(window.location.search);
      const code = q.get("auth_notice");
      if (code) {
        setNotice(AUTH_NOTICE_TR[code] || null);
        setModal({ tab: "login" });
        q.delete("auth_notice");
        const rest = q.toString();
        window.history.replaceState(null, "", `${window.location.pathname}${rest ? `?${rest}` : ""}`);
      }
    }
    const onExpired = () => {
      setUser((u) => {
        if (u) stopWorkspaceSync();
        return null;
      });
      setState("out");
    };
    const onOpen = (e: Event) => {
      const d = (e as CustomEvent<{ tab?: AuthTab; reason?: string }>).detail || {};
      setModal({ tab: d.tab || "register", reason: d.reason });
    };
    window.addEventListener(AUTH_REQUIRED_EVENT, onExpired);
    window.addEventListener(AUTH_OPEN_EVENT, onOpen);
    return () => {
      window.removeEventListener(AUTH_REQUIRED_EVENT, onExpired);
      window.removeEventListener(AUTH_OPEN_EVENT, onOpen);
    };
  }, [refresh]);

  useEffect(() => {
    if (state === "in") void startWorkspaceSync();
  }, [state]);

  const isAdmin = !!user?.is_admin;
  const onAdminPath = ADMIN_PATHS.some((p) => pathname === p || pathname.startsWith(`${p}/`));
  useEffect(() => {
    if (state !== "loading" && !isAdmin && onAdminPath) router.replace("/");
  }, [state, isAdmin, onAdminPath, router]);

  const logout = useCallback(async () => {
    stopWorkspaceSync();
    try {
      await authApi.logout();
    } catch {
      // ignore
    }
    setAuthToken(null);
    try {
      window.sessionStorage.removeItem("qe_ws_hydrated_v1");
    } catch {
      // ignore
    }
    setUser(null);
    setState("out");
  }, []);

  const openAuth = useCallback((tab: AuthTab = "register", reason?: string) => setModal({ tab, reason }), []);
  const closeAuth = useCallback(() => {
    setModal(null);
    setNotice(null);
  }, []);
  const signedIn = useCallback((u: MemberUser) => {
    setUser(u);
    setState("in");
    setModal(null);
    setNotice(null);
  }, []);

  const value = useMemo(
    () => ({ user, isAdmin, isGuest: !user, status: state, authRequired, logout, openAuth, signedIn }),
    [user, isAdmin, state, authRequired, logout, openAuth, signedIn],
  );

  if (onAdminPath && !isAdmin) {
    // /test stays admin-only: nothing of it renders before the session check says admin
    return <Ctx.Provider value={value}><div className="min-h-screen bg-canvas" data-testid="admin-path-guard" /></Ctx.Provider>;
  }
  return (
    <Ctx.Provider value={value}>
      {children}
      {state === "out" && <GuestWelcomeStrip onOpen={openAuth} />}
      {modal && !user && (
        <AuthModal tab={modal.tab} reason={modal.reason} notice={notice} onClose={closeAuth} onSignedIn={signedIn} />
      )}
    </Ctx.Provider>
  );
}

/** Renders its children only for administrators (internal research / brain / test areas). */
export function AdminOnly({ children }: { children: React.ReactNode }) {
  return useContext(Ctx).isAdmin ? <>{children}</> : null;
}
