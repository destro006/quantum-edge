"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import {
  BellRing,
  Check,
  Copy,
  Download,
  FileText,
  Gem,
  Layers,
  Mic,
  Settings2,
  ShieldCheck,
  Smartphone,
  Sparkles,
  TabletSmartphone,
  Zap,
} from "lucide-react";
import { openMobileAppSettings } from "@/components/mobile/MobileAppSettingsSheet";
import { QrCodeSvg } from "@/components/mobile/QrCodeSvg";
import { APK_DIRECT_DOWNLOAD_URL, DEFAULT_PRODUCTION_BACKEND, getSavedServerUrl } from "@/lib/api";
import { openQuantumSpecialist } from "@/lib/assistantApi";

interface BeforeInstallPromptEvent extends Event {
  prompt: () => Promise<void>;
  userChoice: Promise<{ outcome: "accepted" | "dismissed" }>;
}

const ANDROID_CAPABILITIES = [
  {
    title: "Pro Terminal (/) & 17 Canlı Piyasa",
    desc: "Canlı mum grafikleri, EMA/VWAP/Bollinger, 4 sütunlu sinyal matrisi ve tek dokunuş emir bileti.",
  },
  {
    title: "Kişisel Alan (/ozel) & Otonom Mod",
    desc: "Başparmak AL/SAT/AI/İşlemler barı, sürükle-bırak parite sıralama ve özel indikatör kurucu.",
  },
  {
    title: "Sesli Quantum Uzman (tr-TR) & Spotlight",
    desc: "Doğal Türkçe sesli emir icrası, Geri Al / İleri Al fişi ve altın haleli görsel rehberlik.",
  },
  {
    title: "Arka Plan Canlı K/Z & Sinyal Bildirimleri",
    desc: "Ekran kapalıyken bile onaylı AL/SAT sinyallerini ve TP1/TP2/SL olaylarını anında bildirir.",
  },
  {
    title: "Katlanabilir (Fold) & Tablet 2-Panel Kokpit",
    desc: "Galaxy Z Fold, Honor Magic V, Xiaomi Mix Fold ve 10\"–13\" tabletlerde bölünmüş çift panel.",
  },
  {
    title: "Kaydırmalı Acil Durdur & 4 Haneli PIN Kilidi",
    desc: "Cebinizde yanlışlıkla basılmayı önleyen Slide-to-Kill Switch ve kritik ayar PIN koruması.",
  },
  {
    title: "AI Beyin & Uygulama İçi .TXT Rapor Okuyucu",
    desc: "72 saatlik simülasyon, onaylı sinyal PnL karnesi ve tek tıkla kopyalanabilir/paylaşılabilir .TXT rapor.",
  },
  {
    title: "Sunucu URL & Canlı Gecikme (Ping) Testi",
    desc: "Varsayılan bulut sunucusuna otomatik bağlanır; dilediğiniz özel sunucuya 1 saniyede geçer.",
  },
];

export default function MobileInstallPage() {
  const [copied, setCopied] = useState(false);
  const [deferredPwa, setDeferredPwa] = useState<BeforeInstallPromptEvent | null>(null);
  const [pwaStatus, setPwaStatus] = useState<string | null>(null);
  const [activeServer, setActiveServer] = useState(DEFAULT_PRODUCTION_BACKEND);

  useEffect(() => {
    setActiveServer(getSavedServerUrl() || DEFAULT_PRODUCTION_BACKEND);
    const onUrlChange = () => setActiveServer(getSavedServerUrl() || DEFAULT_PRODUCTION_BACKEND);
    const onBeforeInstall = (e: Event) => {
      e.preventDefault();
      setDeferredPwa(e as BeforeInstallPromptEvent);
    };
    window.addEventListener("qe:server-url-changed", onUrlChange);
    window.addEventListener("beforeinstallprompt", onBeforeInstall);
    return () => {
      window.removeEventListener("qe:server-url-changed", onUrlChange);
      window.removeEventListener("beforeinstallprompt", onBeforeInstall);
    };
  }, []);

  const copyApkUrl = async () => {
    try {
      await navigator.clipboard.writeText(APK_DIRECT_DOWNLOAD_URL);
      setCopied(true);
      setTimeout(() => setCopied(false), 2400);
    } catch {
      // ignore
    }
  };

  const triggerPwaInstall = async () => {
    if (!deferredPwa) {
      setPwaStatus(
        "Tarayıcınızın sağ üst (⋮) menüsünden 'Ana Ekrana Ekle / Uygulamayı Yükle' seçeneğine dokunun."
      );
      return;
    }
    await deferredPwa.prompt();
    const choice = await deferredPwa.userChoice;
    setPwaStatus(
      choice.outcome === "accepted"
        ? "QUANTUM EDGE ana ekranınıza eklendi."
        : "Kurulum iptal edildi — dilediğiniz zaman tekrar deneyebilirsiniz."
    );
    setDeferredPwa(null);
  };

  return (
    <div
      data-testid="indir-hub-root"
      className="min-h-dvh bg-[#080B0F] text-ink flex flex-col pt-[var(--qe-safe-top)] pb-[var(--qe-safe-bottom)]"
    >
      {/* Top Bar */}
      <header className="h-12 px-3 sm:px-5 border-b border-[#1E2636] bg-[#0B0F17] flex items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-2 min-w-0">
          <div className="w-7 h-7 rounded-lg bg-gold/15 border border-gold/40 flex items-center justify-center shrink-0">
            <Zap className="w-4 h-4 text-gold" />
          </div>
          <span className="text-xs sm:text-sm font-bold truncate">
            QUANTUM EDGE · Android Kurulum Merkezi
          </span>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            data-testid="indir-open-app-settings-btn"
            onClick={() => openMobileAppSettings()}
            className="h-8 px-2.5 rounded-lg bg-[#111824] hover:bg-[#182234] border border-[#243044] text-xs font-medium text-ink inline-flex items-center gap-1.5"
          >
            <Settings2 className="w-3.5 h-3.5 text-gold shrink-0" />
            <span className="hidden sm:inline">Sunucu &amp; Bildirim</span>
          </button>

          <button
            type="button"
            data-testid="open-specialist-btn"
            onClick={() => openQuantumSpecialist()}
            className="h-8 px-2.5 rounded-lg bg-gold/15 hover:bg-gold/25 border border-gold/50 text-gold text-xs font-semibold inline-flex items-center gap-1"
          >
            <Sparkles className="w-3.5 h-3.5 shrink-0" />
            <span className="hidden md:inline">Quantum Uzman</span>
          </button>

          <Link
            href="/"
            className="h-8 px-2.5 rounded-lg bg-[#111824] border border-[#243044] text-xs font-medium text-ink inline-flex items-center"
          >
            <span>Pro</span>
          </Link>

          <Link
            href="/ozel"
            className="h-8 px-2.5 rounded-lg bg-long/15 border border-long/40 text-xs font-semibold text-long inline-flex items-center gap-1"
          >
            <Gem className="w-3.5 h-3.5 shrink-0" />
            <span>Özel</span>
          </Link>
        </div>
      </header>

      <main className="flex-1 max-w-5xl w-full mx-auto p-3.5 sm:p-6 space-y-5 pb-12">
        {/* HERO: Direct APK Download + Live Scannable QR */}
        <section className="p-4 sm:p-6 rounded-2xl bg-gradient-to-br from-[#0F1522] via-[#0B0F17] to-[#111927] border border-gold/35 shadow-2xl">
          <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-5">
            <div className="space-y-3 flex-1 min-w-0">
              <div className="inline-flex flex-wrap items-center gap-1.5 px-2.5 py-1 rounded-full bg-gold/15 border border-gold/40 text-[11px] font-mono text-gold">
                <Smartphone className="w-3.5 h-3.5" />
                <span>Universal Signed OTA APK · v2.2 · Live Bulut Senkron (Tek Kurulum, Ömür Boyu Güncel)</span>
              </div>

              <h1 className="text-xl sm:text-2xl font-bold text-ink leading-tight">
                QUANTUM EDGE Evrensel Android Uygulaması
              </h1>

              <p className="text-xs sm:text-sm text-muted leading-relaxed">
                Tüm telefonlar (<strong className="text-ink">Xiaomi, Samsung, Honor, Pixel, Oppo</strong>), katlanabilir
                cihazlar (<strong className="text-gold">Z Fold / Mix Fold / Magic V</strong>) ve Android tabletler için
                imzalı kurumsal terminal paketi. Arka plan canlı K/Z servisi, Türkçe sesli{" "}
                <strong className="text-gold">Quantum Uzman</strong> ve 120Hz uyarlanabilir karanlık arayüz içerir.
              </p>

              {/* Primary CTA Buttons */}
              <div className="flex flex-wrap items-center gap-2.5 pt-1">
                <a
                  href={APK_DIRECT_DOWNLOAD_URL}
                  data-testid="direct-apk-download-btn"
                  className="h-11 px-5 rounded-xl bg-gold hover:bg-gold/90 text-[#080B0F] font-bold text-xs sm:text-sm inline-flex items-center gap-2 shadow-[0_0_24px_rgba(212,168,75,0.28)] transition-all"
                >
                  <Download className="w-4 h-4 shrink-0" />
                  <span>Doğrudan Android .APK İndir</span>
                </a>

                <button
                  type="button"
                  data-testid="copy-apk-link-btn"
                  onClick={() => void copyApkUrl()}
                  className="h-11 px-3.5 rounded-xl bg-[#111824] hover:bg-[#172131] border border-[#26354D] text-xs font-semibold text-ink inline-flex items-center gap-1.5"
                >
                  {copied ? (
                    <>
                      <Check className="w-4 h-4 text-long" />
                      <span className="text-long">İndirme Linki Kopyalandı</span>
                    </>
                  ) : (
                    <>
                      <Copy className="w-4 h-4 text-gold" />
                      <span>APK Linkini Kopyala</span>
                    </>
                  )}
                </button>

                <button
                  type="button"
                  data-testid="pwa-install-btn"
                  onClick={() => void triggerPwaInstall()}
                  className="h-11 px-3.5 rounded-xl bg-long/15 hover:bg-long/25 border border-long/45 text-xs font-semibold text-long inline-flex items-center gap-1.5"
                >
                  <TabletSmartphone className="w-4 h-4 shrink-0" />
                  <span>Ana Ekrana Ekle (Web/iOS)</span>
                </button>
              </div>

              {pwaStatus && (
                <div className="p-2.5 rounded-xl bg-[#090D14] border border-gold/35 text-xs text-gold">
                  {pwaStatus}
                </div>
              )}

              <div className="pt-1 flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] font-mono text-muted">
                <span>Aktif Sunucu: {activeServer}</span>
                <span>İmza: V1 + V2 Universal Release</span>
              </div>
            </div>

            {/* Scannable QR Card */}
            <div className="w-full md:w-auto flex flex-col items-center p-3.5 rounded-2xl bg-[#080B0F] border border-[#243044] gap-2 shrink-0">
              <QrCodeSvg value={APK_DIRECT_DOWNLOAD_URL} size={168} />
              <div className="text-center space-y-0.5">
                <div className="text-[11px] font-semibold text-gold">Kamerayla Okut &amp; İndir</div>
                <div className="text-[10px] text-muted">Bilgisayar ekranından doğrudan telefona kurun</div>
              </div>
            </div>
          </div>
        </section>

        {/* 3-Step Brand-Specific Installation Guide */}
        <section className="space-y-3">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-sm sm:text-base font-bold text-ink flex items-center gap-2">
              <ShieldCheck className="w-4 h-4 text-long" />
              <span>3 Adımda Telefon &amp; Tablete Hızlı Kurulum Rehberi</span>
            </h2>
            <button
              type="button"
              onClick={() => openMobileAppSettings()}
              className="text-xs font-semibold text-gold hover:underline inline-flex items-center gap-1"
            >
              <BellRing className="w-3.5 h-3.5" />
              <span>Uygulama Ayarlarını Aç</span>
            </button>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
            <div className="p-4 rounded-2xl bg-[#0B0F17] border border-[#1E2636] space-y-2">
              <div className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded bg-gold/15 text-gold font-mono font-bold text-[10px]">
                1 · XIAOMI / REDMI / POCO (HyperOS &amp; MIUI)
              </div>
              <ol className="space-y-1.5 text-muted list-decimal list-inside leading-relaxed">
                <li>
                  Yukarıdaki <strong className="text-ink">Doğrudan Android .APK İndir</strong> düğmesine dokunun.
                </li>
                <li>
                  İndirilen dosyayı açtığınızda çıkan pencerede{" "}
                  <strong className="text-gold">&ldquo;Bu kaynaktan uygulamalara izin ver&rdquo;</strong> anahtarını açın.
                </li>
                <li>
                  HyperOS güvenlik taraması bittiğinde <strong className="text-long">Yükle</strong> ve ardından{" "}
                  <strong className="text-ink">Bildirimlere İzin Ver</strong> seçeneğini onaylayın.
                </li>
              </ol>
            </div>

            <div className="p-4 rounded-2xl bg-[#0B0F17] border border-[#1E2636] space-y-2">
              <div className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded bg-long/15 text-long font-mono font-bold text-[10px]">
                2 · SAMSUNG GALAXY (One UI 6/7 · Z Fold · Tab S)
              </div>
              <ol className="space-y-1.5 text-muted list-decimal list-inside leading-relaxed">
                <li>
                  One UI 6+ cihazlarda kurulum engellenirse{" "}
                  <strong className="text-ink">Ayarlar → Güvenlik ve Gizlilik → Otomatik Engelleyici</strong>&apos;yi
                  kurulum süresince kapatın.
                </li>
                <li>
                  <code className="text-gold">QuantumEdge-Android-Universal.apk</code> dosyasına dokunup{" "}
                  <strong className="text-long">Yine de Yükle</strong> deyin.
                </li>
                <li>
                  Z Fold veya Galaxy Tab iç ekranını açtığınızda <strong className="text-ink">2-Panelli Bölünmüş Kokpit</strong>{" "}
                  otomatik aktifleşir.
                </li>
              </ol>
            </div>

            <div className="p-4 rounded-2xl bg-[#0B0F17] border border-[#1E2636] space-y-2">
              <div className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded bg-indigo-500/15 text-indigo-300 font-mono font-bold text-[10px]">
                3 · HONOR / HUAWEI / OPPO / TABLET &amp; MASA MODU
              </div>
              <ol className="space-y-1.5 text-muted list-decimal list-inside leading-relaxed">
                <li>
                  <strong className="text-ink">Dosyalar → İndirilenler</strong> klasöründen APK paketini kurup açın.
                </li>
                <li>
                  Arka planda kesintisiz sinyal bildirimi için{" "}
                  <strong className="text-gold">Pil Optimizasyonu → Kısıtlama Yok</strong> izni verin.
                </li>
                <li>
                  Masa standında kullanırken uygulama içinden <strong className="text-long">Masa Modu (Ekranı Açık Tut)</strong>{" "}
                  seçeneğini açabilirsiniz.
                </li>
              </ol>
            </div>
          </div>
        </section>

        {/* Full Feature Parity Matrix */}
        <section className="p-4 sm:p-5 rounded-2xl bg-[#0B0F17] border border-[#1E2636] space-y-3.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Layers className="w-4 h-4 text-gold" />
              <h2 className="text-sm sm:text-base font-bold text-ink">
                %100 Masaüstü &amp; Mobil Özellik Eşliği (Pro + Kişisel Alan)
              </h2>
            </div>
            <span className="text-[11px] font-mono text-long">8 / 8 Modül Tam Kontrol</span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs">
            {ANDROID_CAPABILITIES.map((item) => (
              <div
                key={item.title}
                className="p-3 rounded-xl bg-[#080B0F] border border-[#1A2230] space-y-1"
              >
                <div className="font-semibold text-ink flex items-center gap-1.5">
                  <span className="w-1.5 h-1.5 rounded-full bg-gold shrink-0" />
                  <span>{item.title}</span>
                </div>
                <p className="text-[11px] text-muted leading-relaxed">{item.desc}</p>
              </div>
            ))}
          </div>

          <div className="pt-1 flex flex-wrap items-center justify-between gap-2 border-t border-[#1A2230] text-[11px] text-muted">
            <span className="inline-flex items-center gap-1.5">
              <Mic className="w-3.5 h-3.5 text-gold" />
              <span>Android WebView mikrofon köprüsü + Groq Whisper / Gemini ses yedeklemesi dahildir.</span>
            </span>
            <span className="inline-flex items-center gap-1.5">
              <FileText className="w-3.5 h-3.5 text-long" />
              <span>AI Beyin sekmesinden .TXT denetim raporunu telefonunuzda okuyup paylaşabilirsiniz.</span>
            </span>
          </div>
        </section>
      </main>
    </div>
  );
}
