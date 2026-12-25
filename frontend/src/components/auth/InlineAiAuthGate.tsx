"use client";

import { useAuth } from "@/components/auth/AuthProvider";
import { AuthForm } from "@/components/auth/AuthForm";

export const AI_GATE_BULLETS_TR = [
  "🤖 7/24 Otonom AI Bot & Akıllı Sinyal Takibi",
  "⭐ Kişisel Strateji & Grafik Düzeni Hafızası",
  "⚡ Şu Anda %100 Ücretsiz & Sınırsız Üyelik",
];

/**
 * Embedded membership card inside the AI panels. Guests sign in or register right here; the panel unlocks in
 * place (no reload), so the selected pair and timeframe stay where they were.
 */
export function InlineAiAuthGate({
  title = "AI Bot üyelere açık",
  compact = false,
  children,
}: {
  title?: string;
  compact?: boolean;
  children?: React.ReactNode;
}) {
  const { user, status, signedIn } = useAuth();
  if (user) return <>{children}</>;
  if (status === "loading") {
    return (
      <div className="p-4 text-center text-[11px] text-muted" data-testid="ai-auth-gate-loading">
        Oturum kontrol ediliyor…
      </div>
    );
  }
  return (
    <div
      data-testid="ai-auth-gate"
      className={`rounded-2xl border border-gold/30 bg-gradient-to-b from-[#151C26]/90 to-[#0B0F17]/90 backdrop-blur ${compact ? "p-3 space-y-2.5" : "p-4 space-y-3"}`}
    >
      <div className="space-y-1">
        <div className="text-sm font-bold text-gold">{title}</div>
        <div className="text-[11px] text-muted">Ücretsiz üye olun, AI Bot bu panelde hemen açılsın.</div>
      </div>
      <ul className="space-y-1.5 text-[12px] text-ink" data-testid="ai-auth-gate-bullets">
        {AI_GATE_BULLETS_TR.map((b) => (
          <li key={b} className="leading-snug">{b}</li>
        ))}
      </ul>
      <AuthForm initialTab="register" compact onSignedIn={signedIn} />
    </div>
  );
}
