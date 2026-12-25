"use client";

import { useEffect, useState } from "react";
import { X } from "lucide-react";
import type { AuthTab } from "@/components/auth/AuthForm";

const KEY = "qe_guest_welcome_dismissed_v1";
const PERKS_TR = ["🤖 7/24 AI Bot", "🧠 Kişisel Grafik Hafızası", "⭐ Favori Pariteler & Anlık Bildirimler"];

/** Dismissible strip for guests: what a free membership adds. Remembered per browser once closed. */
export function GuestWelcomeStrip({ onOpen }: { onOpen: (tab?: AuthTab, reason?: string) => void }) {
  const [show, setShow] = useState(false);
  useEffect(() => {
    try {
      setShow(window.localStorage.getItem(KEY) !== "1");
    } catch {
      setShow(true);
    }
  }, []);
  if (!show) return null;
  const dismiss = () => {
    setShow(false);
    try {
      window.localStorage.setItem(KEY, "1");
    } catch {
      // storage disabled
    }
  };
  return (
    <div
      data-testid="guest-welcome-strip"
      className="fixed z-[120] left-1/2 -translate-x-1/2 bottom-16 md:bottom-12 w-[calc(100%-1.5rem)] max-w-2xl rounded-xl border border-gold/35 bg-[#0F141C]/85 backdrop-blur-lg shadow-[0_10px_40px_rgba(0,0,0,0.5)] px-3 py-2 flex items-center gap-2 text-[11px] sm:text-xs"
    >
      <span className="font-semibold text-gold shrink-0">Hoş geldiniz!</span>
      <span className="hidden sm:flex flex-wrap gap-x-3 gap-y-0.5 text-ink/90 min-w-0">
        {PERKS_TR.map((p) => (
          <span key={p} className="whitespace-nowrap">{p}</span>
        ))}
      </span>
      <span className="sm:hidden text-ink/90 truncate min-w-0">Ücretsiz üyelikle AI Bot ve kişisel hafıza</span>
      <button
        type="button"
        data-testid="guest-welcome-signup"
        onClick={() => onOpen("register")}
        className="ml-auto shrink-0 h-7 px-3 rounded-lg bg-gold text-[#080B0F] font-bold shadow-[0_0_14px_rgba(212,175,55,0.45)]"
      >
        Ücretsiz Kayıt Ol
      </button>
      <button
        type="button"
        data-testid="guest-welcome-dismiss"
        onClick={dismiss}
        aria-label="Kapat"
        className="shrink-0 w-7 h-7 rounded-full inline-flex items-center justify-center text-muted hover:text-ink"
      >
        <X className="w-3.5 h-3.5" />
      </button>
    </div>
  );
}
