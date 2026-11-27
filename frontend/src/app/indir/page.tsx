"use client";

import Link from "next/link";
import { Gem, Mic, Smartphone, Sparkles, Zap } from "lucide-react";
import { openQuantumSpecialist } from "@/lib/assistantApi";

export default function MobileInstallPage() {
  return (
    <div className="min-h-dvh bg-canvas text-ink flex flex-col">
      <header className="h-12 px-4 border-b border-hairline bg-panel flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <div className="w-7 h-7 rounded-lg bg-gold/15 border border-gold/40 flex items-center justify-center">
            <Zap className="w-4 h-4 text-gold" />
          </div>
          <span className="text-sm font-bold">QUANTUM EDGE · Mobil &amp; Android Kurulum</span>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            data-testid="open-specialist-btn"
            onClick={() => openQuantumSpecialist()}
            className="h-8 px-3 rounded-lg bg-gold/15 hover:bg-gold/25 border border-gold/50 text-gold text-xs font-semibold inline-flex items-center gap-1.5"
          >
            <Sparkles className="w-3.5 h-3.5" />
            <span>Quantum Uzman</span>
          </button>
          <Link
            href="/"
            className="h-8 px-3 rounded-lg bg-elevated border border-hairline text-xs font-medium text-ink inline-flex items-center gap-1"
          >
            <span>Pro Terminal</span>
          </Link>
          <Link
            href="/ozel"
            className="h-8 px-3 rounded-lg bg-long/15 border border-long/40 text-xs font-semibold text-long inline-flex items-center gap-1"
          >
            <Gem className="w-3.5 h-3.5" />
            <span>Kişisel Alan</span>
          </Link>
        </div>
      </header>

      <main className="flex-1 max-w-3xl w-full mx-auto p-4 sm:p-6 space-y-4">
        <section className="p-5 rounded-2xl bg-panel border border-hairline space-y-3">
          <div className="flex items-center gap-2.5 text-gold">
            <Smartphone className="w-5 h-5" />
            <h1 className="text-lg font-bold text-ink">Mobil Kokpit &amp; Sesli Quantum Uzman Deneyimi</h1>
          </div>
          <p className="text-xs sm:text-sm text-muted leading-relaxed">
            QUANTUM EDGE hem Pro Terminal (<code className="text-gold">/</code>) hem de Kişisel Alan (
            <code className="text-long">/ozel</code>) üzerinde tam ekran mobil uygulama ergonomisi, başparmak işlem
            barı, Türkçe sesli komut (<code className="text-ink">tr-TR</code>) ve görsel Spotlight rehberliği ile çalışır.
          </p>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1 text-xs">
            <div className="p-3.5 rounded-xl bg-canvas border border-hairline space-y-1.5">
              <div className="font-semibold text-ink flex items-center gap-1.5">
                <Mic className="w-4 h-4 text-gold" />
                <span>Türkçe Sesli Komut &amp; Bulut Yedekleme</span>
              </div>
              <p className="text-muted leading-relaxed">
                Web Speech API ve Groq Whisper / Gemini Audio yedeklemesi sayesinde masaüstü, mobil tarayıcı ve Android
                WebView üzerinde tek dokunuşla sesli emir verebilirsiniz.
              </p>
            </div>
            <div className="p-3.5 rounded-xl bg-canvas border border-hairline space-y-1.5">
              <div className="font-semibold text-ink flex items-center gap-1.5">
                <Sparkles className="w-4 h-4 text-long" />
                <span>Ana Ekrana Ekle (iOS / Android)</span>
              </div>
              <p className="text-muted leading-relaxed">
                Tarayıcınızın menüsünden <strong>&ldquo;Ana Ekrana Ekle&rdquo;</strong> seçeneği ile adres çubuğu olmadan
                tam ekran yerel uygulama modunda başlatabilirsiniz.
              </p>
            </div>
          </div>
        </section>
      </main>
    </div>
  );
}
