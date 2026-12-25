"use client";

import { useEffect } from "react";
import { X } from "lucide-react";
import { AuthForm, type AuthTab } from "@/components/auth/AuthForm";
import type { MemberUser } from "@/lib/auth";

/** Glassmorphism sign-in / sign-up popup over the live terminal. ESC or a click on the backdrop closes it. */
export function AuthModal({
  tab,
  reason,
  notice,
  onClose,
  onSignedIn,
}: {
  tab: AuthTab;
  reason?: string | null;
  notice?: string | null;
  onClose: () => void;
  onSignedIn: (u: MemberUser) => void;
}) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div
      className="fixed inset-0 z-[300] flex items-center justify-center p-4 bg-[#05070B]/60 backdrop-blur-md"
      data-testid="auth-modal"
      role="dialog"
      aria-modal="true"
      aria-label="Giriş Yap veya Ücretsiz Kayıt Ol"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="relative w-full max-w-sm rounded-2xl border border-white/10 bg-[#0F141C]/75 backdrop-blur-xl p-5 space-y-4 shadow-[0_20px_60px_rgba(0,0,0,0.55)]">
        <button
          type="button"
          data-testid="auth-modal-close"
          onClick={onClose}
          aria-label="Kapat"
          className="absolute top-3 right-3 w-8 h-8 rounded-full inline-flex items-center justify-center text-muted hover:text-ink hover:bg-white/5"
        >
          <X className="w-4 h-4" />
        </button>
        <div className="text-center space-y-1 pr-6 pl-6">
          <div className="text-lg font-bold text-gold tracking-wide">QUANTUM EDGE</div>
          <div className="text-xs text-muted">{reason || "Yapay Zekâ Destekli Sinyal Terminali · Ücretsiz Üyelik"}</div>
        </div>
        <AuthForm initialTab={tab} notice={notice} onSignedIn={onSignedIn} />
      </div>
    </div>
  );
}
