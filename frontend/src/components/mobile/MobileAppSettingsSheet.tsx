"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import {
  Activity,
  Bell,
  CheckCircle2,
  Download,
  Lock,
  MonitorSmartphone,
  RefreshCw,
  RotateCcw,
  Save,
  Server,
  Smartphone,
  Trash2,
  Vibrate,
  X,
} from "lucide-react";
import {
  APK_DIRECT_DOWNLOAD_URL,
  DEFAULT_PRODUCTION_BACKEND,
  getApiBase,
  getNativeAndroidBridge,
  getSavedServerUrl,
  isNativeAndroidRuntime,
  sanitizeServerUrl,
  setSavedServerUrl,
} from "@/lib/api";
import { triggerAndroidHaptic } from "@/lib/assistantApi";

export const APP_PREFS_STORAGE_KEY = "qe_mobile_app_prefs_v1";
export const PIN_LOCK_STORAGE_KEY = "qe_security_pin_v1";

export type AlertCooldownMinutes = 15 | 45 | 120 | -1;

export interface MobileAppPreferences {
  notifyQualifiedSignals: boolean;
  notifyTradeEvents: boolean;
  notifyBreakingShocks: boolean;
  ongoingStatusBar: boolean;
  hideOngoingWhenIdle: boolean;
  alertCooldownMinutes: AlertCooldownMinutes;
  keepScreenAwake: boolean;
  hapticsEnabled: boolean;
  pinLockEnabled: boolean;
}

const DEFAULT_PREFS: MobileAppPreferences = {
  notifyQualifiedSignals: true,
  notifyTradeEvents: true,
  notifyBreakingShocks: true,
  ongoingStatusBar: true,
  hideOngoingWhenIdle: true,
  alertCooldownMinutes: 45,
  keepScreenAwake: false,
  hapticsEnabled: true,
  pinLockEnabled: false,
};

export function loadMobileAppPrefs(): MobileAppPreferences {
  if (typeof window === "undefined") return DEFAULT_PREFS;
  try {
    const raw = window.localStorage.getItem(APP_PREFS_STORAGE_KEY);
    if (!raw) return DEFAULT_PREFS;
    return { ...DEFAULT_PREFS, ...(JSON.parse(raw) as Partial<MobileAppPreferences>) };
  } catch {
    return DEFAULT_PREFS;
  }
}

export function openMobileAppSettings(): void {
  if (typeof window === "undefined") return;
  window.dispatchEvent(new CustomEvent("qe:open-mobile-settings"));
}

export function verifySecurityPinIfEnabled(actionLabelTr: string): boolean {
  if (typeof window === "undefined") return true;
  try {
    const prefs = loadMobileAppPrefs();
    const savedPin = window.localStorage.getItem(PIN_LOCK_STORAGE_KEY) || "";
    if (!prefs.pinLockEnabled || !savedPin) return true;
    const entered = window.prompt(`🔒 ${actionLabelTr} için 4 haneli güvenlik PIN kodunuzu girin:`);
    if (entered === savedPin) return true;
    window.alert("Hatalı PIN kodu — güvenlik kilidi işlemi engelledi.");
    return false;
  } catch {
    return true;
  }
}

export function MobileAppSettingsSheet() {
  const [open, setOpen] = useState(false);
  const [serverInput, setServerInput] = useState(DEFAULT_PRODUCTION_BACKEND);
  const [prefs, setPrefs] = useState<MobileAppPreferences>(DEFAULT_PREFS);
  const [pinInput, setPinInput] = useState("");
  const [pingLoading, setPingLoading] = useState(false);
  const [pingResult, setPingResult] = useState<{
    ok: boolean;
    ms: number;
    message: string;
  } | null>(null);
  const [nativeVersion, setNativeVersion] = useState<string | null>(null);
  const [clientCoreVersion, setClientCoreVersion] = useState<number>(2);
  const [requiredCoreVersion, setRequiredCoreVersion] = useState<number>(2);
  const [coreUpdateStatus, setCoreUpdateStatus] = useState<string | null>(null);
  const wakeLockRef = useRef<{ release?: () => Promise<void> } | null>(null);

  useEffect(() => {
    const savedUrl = getSavedServerUrl();
    const effectiveBase = savedUrl || getApiBase() || DEFAULT_PRODUCTION_BACKEND;
    setServerInput(effectiveBase);
    const loadedPrefs = loadMobileAppPrefs();
    setPrefs(loadedPrefs);
    if (isNativeAndroidRuntime()) {
      void fetch(`${effectiveBase}/api/settings`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mobile_hide_idle_bar: Boolean(loadedPrefs.hideOngoingWhenIdle || !loadedPrefs.ongoingStatusBar),
          mobile_shock_alerts: Boolean(loadedPrefs.notifyBreakingShocks),
        }),
      }).catch(() => {});
    }
    try {
      setPinInput(window.localStorage.getItem(PIN_LOCK_STORAGE_KEY) || "");
    } catch {
      // ignore
    }
    const bridge = getNativeAndroidBridge();
    if (bridge?.getAppVersion) {
      try {
        setNativeVersion(bridge.getAppVersion());
      } catch {
        // ignore
      }
    }
    if (bridge?.getCoreVersion) {
      try {
        setClientCoreVersion(Number(bridge.getCoreVersion()) || 2);
      } catch {
        setClientCoreVersion(1);
      }
    } else if (bridge) {
      setClientCoreVersion(1);
    }
    if (open) {
      void fetch(`${effectiveBase}/api/health`, { cache: "no-store" })
        .then((r) => (r.ok ? r.json() : null))
        .then((d: { required_native_core_version?: number } | null) => {
          if (d && typeof d.required_native_core_version === "number") {
            setRequiredCoreVersion(d.required_native_core_version);
          }
        })
        .catch(() => {});
    }
  }, [open]);

  // Global event listeners to open sheet & receive native core self-updater feedback
  useEffect(() => {
    const onOpen = () => setOpen(true);
    const onCoreVer = (ev: Event) => {
      const detail = (ev as CustomEvent<{ requiredCoreVersion?: number }>).detail;
      if (detail && typeof detail.requiredCoreVersion === "number") {
        setRequiredCoreVersion(detail.requiredCoreVersion);
      }
    };
    const onApkStatus = (ev: Event) => {
      const detail = (ev as CustomEvent<{ stage?: string; message?: string }>).detail;
      if (detail?.message) {
        setCoreUpdateStatus(detail.message);
      }
    };
    window.addEventListener("qe:open-mobile-settings", onOpen);
    window.addEventListener("qe:server-core-version", onCoreVer);
    window.addEventListener("qe:apk-update-status", onApkStatus);
    return () => {
      window.removeEventListener("qe:open-mobile-settings", onOpen);
      window.removeEventListener("qe:server-core-version", onCoreVer);
      window.removeEventListener("qe:apk-update-status", onApkStatus);
    };
  }, []);

  // Apply Screen WakeLock & Native KeepScreenOn
  const syncWakeLock = useCallback(async (keepAwake: boolean) => {
    try {
      getNativeAndroidBridge()?.setKeepScreenOn?.(keepAwake);
    } catch {
      // ignore
    }
    if (typeof navigator === "undefined") return;
    const nav = navigator as unknown as {
      wakeLock?: { request: (type: "screen") => Promise<{ release: () => Promise<void> }> };
    };
    if (keepAwake && nav.wakeLock) {
      try {
        wakeLockRef.current = await nav.wakeLock.request("screen");
      } catch {
        // ignore unsupported or background tab error
      }
    } else if (!keepAwake && wakeLockRef.current?.release) {
      try {
        await wakeLockRef.current.release();
      } catch {
        // ignore
      }
      wakeLockRef.current = null;
    }
  }, []);

  const updatePrefs = (patch: Partial<MobileAppPreferences>) => {
    setPrefs((prev) => {
      const next = { ...prev, ...patch };
      try {
        window.localStorage.setItem(APP_PREFS_STORAGE_KEY, JSON.stringify(next));
      } catch {
        // ignore
      }
      const anyBgMonitor =
        next.notifyQualifiedSignals ||
        next.notifyTradeEvents ||
        next.notifyBreakingShocks ||
        next.ongoingStatusBar;
      try {
        const bridge = getNativeAndroidBridge();
        bridge?.setMonitoringEnabled?.(anyBgMonitor);
        bridge?.setSignalAlertsEnabled?.(next.notifyQualifiedSignals);
        bridge?.setTradeAlertsEnabled?.(next.notifyTradeEvents);
        bridge?.setAlertCooldownMinutes?.(next.alertCooldownMinutes);
      } catch {
        // ignore
      }
      const apiBase = getSavedServerUrl() || getApiBase() || DEFAULT_PRODUCTION_BACKEND;
      void fetch(`${apiBase}/api/settings`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mobile_hide_idle_bar: Boolean(next.hideOngoingWhenIdle || !next.ongoingStatusBar),
          mobile_shock_alerts: Boolean(next.notifyBreakingShocks),
        }),
      }).catch(() => {});
      if ("keepScreenAwake" in patch) {
        void syncWakeLock(Boolean(next.keepScreenAwake));
      }
      if (next.hapticsEnabled) {
        triggerAndroidHaptic("execute");
      }
      if (
        (patch.notifyQualifiedSignals || patch.notifyTradeEvents) &&
        typeof window !== "undefined" &&
        "Notification" in window &&
        Notification.permission === "default"
      ) {
        void Notification.requestPermission();
      }
      return next;
    });
  };

  const testServerPing = async (targetRaw?: string) => {
    const candidate = sanitizeServerUrl(targetRaw ?? serverInput) || DEFAULT_PRODUCTION_BACKEND;
    setPingLoading(true);
    setPingResult(null);
    const t0 = performance.now();
    try {
      const res = await fetch(`${candidate}/api/health`, {
        method: "GET",
        cache: "no-store",
      });
      const ms = Math.max(1, Math.round(performance.now() - t0));
      if (!res.ok) {
        setPingResult({ ok: false, ms, message: `HTTP ${res.status} yanıtı alındı` });
        return;
      }
      const body = (await res.json()) as { ok?: boolean; instruments?: number };
      setPingResult({
        ok: Boolean(body.ok),
        ms,
        message: `Bağlı · ${ms}ms gecikme · ${body.instruments ?? 17} parite aktif`,
      });
    } catch {
      const ms = Math.max(1, Math.round(performance.now() - t0));
      setPingResult({
        ok: false,
        ms,
        message: "Sunucuya ulaşılamadı — adresi veya Wi-Fi/Mobil veriyi kontrol edin.",
      });
    } finally {
      setPingLoading(false);
    }
  };

  const handleSaveServerUrl = () => {
    const cleaned = sanitizeServerUrl(serverInput) || DEFAULT_PRODUCTION_BACKEND;
    if (cleaned === DEFAULT_PRODUCTION_BACKEND) {
      setSavedServerUrl("");
      setServerInput(DEFAULT_PRODUCTION_BACKEND);
    } else {
      setSavedServerUrl(cleaned);
      setServerInput(cleaned);
    }
    void testServerPing(cleaned);
    if (prefs.hapticsEnabled) triggerAndroidHaptic("execute");
  };

  const handleResetServerUrl = () => {
    setSavedServerUrl("");
    setServerInput(DEFAULT_PRODUCTION_BACKEND);
    void testServerPing(DEFAULT_PRODUCTION_BACKEND);
  };

  const handleSavePin = () => {
    const digits = pinInput.replace(/\D/g, "").slice(0, 4);
    if (digits.length !== 4) {
      setPingResult({ ok: false, ms: 0, message: "PIN kilidi için tam 4 rakam girin." });
      return;
    }
    try {
      window.localStorage.setItem(PIN_LOCK_STORAGE_KEY, digits);
      setPinInput(digits);
      updatePrefs({ pinLockEnabled: true });
      setPingResult({ ok: true, ms: 0, message: "4 haneli güvenlik PIN kilidi etkinleştirildi." });
    } catch {
      // ignore
    }
  };

  if (!open) return null;

  const isNative = isNativeAndroidRuntime();

  return (
    <div
      onClick={() => setOpen(false)}
      className="fixed inset-0 z-[85] bg-black/70 backdrop-blur-[2px] flex items-end sm:items-center justify-center p-0 sm:p-4 select-none"
    >
      <section
        data-testid="mobile-app-settings-sheet"
        onClick={(e) => e.stopPropagation()}
        className="w-full sm:w-[min(560px,96vw)] max-h-[88dvh] rounded-t-2xl sm:rounded-2xl bg-[#0D121B] border-t sm:border border-[#263349] shadow-2xl flex flex-col overflow-hidden pb-[env(safe-area-inset-bottom)]"
      >
        <div className="sm:hidden w-10 h-1 rounded-full bg-[#2B384E] mx-auto mt-2 shrink-0" />

        {/* Header */}
        <header className="px-4 py-3 border-b border-[#1E293B] bg-[#090D14] flex items-center justify-between gap-2 shrink-0">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="w-8 h-8 rounded-xl bg-gold/15 border border-gold/50 flex items-center justify-center shrink-0">
              <Smartphone className="w-4 h-4 text-gold" />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <h2 className="text-sm font-bold text-ink truncate">
                  Mobil &amp; Android Uygulama Ayarları
                </h2>
                <span className="px-1.5 py-0.5 rounded bg-long/15 border border-long/40 font-mono text-[10px] text-long">
                  {isNative ? `Native APK ${nativeVersion ? `v${nativeVersion}` : ""}` : "Web / PWA"}
                </span>
              </div>
              <p className="text-[11px] text-muted truncate">
                Sunucu Bağlantısı · Arka Plan Bildirimleri · Masa Modu · PIN Kilidi
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={() => setOpen(false)}
            className="h-8 w-8 rounded-lg bg-[#111824] hover:bg-[#182232] border border-[#1E293B] text-muted hover:text-ink inline-flex items-center justify-center shrink-0"
            aria-label="Kapat"
          >
            <X className="w-4 h-4" />
          </button>
        </header>

        {/* Body */}
        <div className="flex-1 overflow-y-auto p-4 space-y-3.5 text-xs">
          {/* 1. Server URL & Live Ping */}
          <div className="p-3.5 rounded-xl bg-[#090D14] border border-[#1E293B] space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <span className="font-semibold text-gold inline-flex items-center gap-1.5">
                <Server className="w-3.5 h-3.5" />
                <span>1. Canlı Sunucu Adresi (Server URL)</span>
              </span>
              <button
                type="button"
                onClick={handleResetServerUrl}
                className="text-[11px] text-muted hover:text-gold inline-flex items-center gap-1"
              >
                <RotateCcw className="w-3 h-3" />
                <span>Varsayılan</span>
              </button>
            </div>

            <input
              data-testid="mobile-server-url-input"
              value={serverInput}
              onChange={(e) => setServerInput(e.target.value)}
              placeholder={DEFAULT_PRODUCTION_BACKEND}
              className="w-full h-10 px-3 rounded-xl bg-[#111824] border border-[#253349] focus:border-gold font-mono text-xs text-ink outline-none"
            />

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                data-testid="mobile-server-ping-btn"
                onClick={() => void testServerPing()}
                disabled={pingLoading}
                className="h-9 px-3 rounded-xl bg-[#131C2B] hover:bg-[#1B273B] border border-[#26354D] text-ink font-semibold inline-flex items-center gap-1.5"
              >
                <RefreshCw className={`w-3.5 h-3.5 text-gold ${pingLoading ? "animate-spin" : ""}`} />
                <span>{pingLoading ? "Ölçülüyor..." : "Gecikme (Ping) Testi"}</span>
              </button>

              <button
                type="button"
                data-testid="mobile-server-save-btn"
                onClick={handleSaveServerUrl}
                className="h-9 px-3.5 rounded-xl bg-gold hover:bg-gold/90 text-canvas font-bold inline-flex items-center gap-1.5 ml-auto"
              >
                <Save className="w-3.5 h-3.5" />
                <span>Kaydet &amp; Bağlan</span>
              </button>
            </div>

            {pingResult && (
              <div
                data-testid="mobile-server-ping-result"
                className={`p-2.5 rounded-lg border font-mono text-[11px] flex items-center gap-2 ${
                  pingResult.ok
                    ? "bg-long/10 border-long/40 text-long"
                    : "bg-short/10 border-short/40 text-short"
                }`}
              >
                {pingResult.ok ? (
                  <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                ) : (
                  <Activity className="w-3.5 h-3.5 shrink-0" />
                )}
                <span>{pingResult.message}</span>
              </div>
            )}
          </div>

          {/* 2. Background Notifications */}
          <div className="p-3.5 rounded-xl bg-[#090D14] border border-[#1E293B] space-y-2.5">
            <div className="font-semibold text-gold inline-flex items-center gap-1.5">
              <Bell className="w-3.5 h-3.5" />
              <span>2. Android Arka Plan Bildirim Kontrolü</span>
            </div>

            {(
              [
                [
                  "notifyQualifiedSignals",
                  "Onaylı AL / SAT Sinyalleri",
                  "Yeni QUALIFIED kurulum oluştuğunda üstten sesli/titreşimli uyarı gönderir.",
                ],
                [
                  "notifyTradeEvents",
                  "Açılan / Kapanan İşlemler (TP1 · TP2 · SL)",
                  "Kâr alma, başa baş (BE) ve stop olaylarını anında bildirir.",
                ],
                [
                  "notifyBreakingShocks",
                  "🚨 Son Dakika Piyasa Şoku (𝕏 / Makro 88+)",
                  "Doğrulanmış yüksek aciliyetli X/Makro şoklarında 60dk kilitli uyarı gönderir.",
                ],
                [
                  "ongoingStatusBar",
                  "Canlı K/Z Durum Çubuğu (Foreground Servis)",
                  "Android bildirim çekmecesinde açık işlem ve günlük K/Z özetini canlı tutar.",
                ],
                [
                  "hideOngoingWhenIdle",
                  "Açık İşlem Yokken Sabit Bildirimi Gizle",
                  "Açık işleminiz yokken 'Açık: 0 · Günlük K/Z: +$0.00' sabit çubuğunu sessize alır; işlem açıldığında gösterir.",
                ],
              ] as [keyof MobileAppPreferences, string, string][]
            ).map(([key, title, desc]) => {
              const checked = Boolean(prefs[key]);
              return (
                <label
                  key={key}
                  className="p-2.5 rounded-xl bg-[#111824] border border-[#1E293B] flex items-center justify-between gap-3 cursor-pointer"
                >
                  <div className="min-w-0">
                    <div className="font-medium text-ink">{title}</div>
                    <div className="text-[10px] text-muted leading-snug">{desc}</div>
                  </div>
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={(e) => updatePrefs({ [key]: e.target.checked })}
                    className="w-4 h-4 accent-[#D4A84B] shrink-0"
                  />
                </label>
              );
            })}

            {/* Cooldown Selector + Clear Active Notifications */}
            <div
              data-testid="alert-cooldown-selector"
              className="p-2.5 rounded-xl bg-[#111824] border border-[#1E293B] space-y-2"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-medium text-ink">Sinyal Bildirim Sıklığı (Aynı Yön Kilidi)</span>
                <span className="text-[10px] font-mono text-gold">
                  {prefs.alertCooldownMinutes === -1
                    ? "Sadece Dönüşte"
                    : prefs.alertCooldownMinutes === 120
                      ? "2 Saat"
                      : `${prefs.alertCooldownMinutes} dk`}
                </span>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5">
                {(
                  [
                    [15, "15 dk"],
                    [45, "45 dk (Önerilen)"],
                    [120, "2 Saat"],
                    [-1, "Yalnızca Yön Değişiminde"],
                  ] as [AlertCooldownMinutes, string][]
                ).map(([mins, label]) => {
                  const active = prefs.alertCooldownMinutes === mins;
                  return (
                    <button
                      key={mins}
                      type="button"
                      onClick={() => updatePrefs({ alertCooldownMinutes: mins })}
                      className={`min-h-[34px] px-2 py-1 rounded-lg border text-[11px] font-medium leading-tight transition-colors ${
                        active
                          ? "bg-gold/15 border-gold text-gold font-semibold"
                          : "bg-[#090D14] border-[#1E293B] text-muted hover:text-ink"
                      }`}
                    >
                      {label}
                    </button>
                  );
                })}
              </div>
              <div className="flex items-center justify-between gap-2 pt-1 border-t border-[#1E293B]">
                <span className="text-[10px] text-muted">
                  Her parite için tek bildirim kartı kullanılır; üst üste yığılma engellenir.
                </span>
                <button
                  type="button"
                  data-testid="clear-active-notifications-btn"
                  onClick={() => {
                    try {
                      getNativeAndroidBridge()?.clearActiveNotifications?.();
                    } catch {
                      // ignore
                    }
                    setPingResult({
                      ok: true,
                      ms: 0,
                      message: "Aktif sinyal ve işlem bildirim kartları temizlendi.",
                    });
                    if (prefs.hapticsEnabled) triggerAndroidHaptic("execute");
                  }}
                  className="h-8 px-2.5 rounded-lg bg-[#090D14] hover:bg-[#172132] border border-[#26354D] text-[11px] font-semibold text-ink inline-flex items-center gap-1 shrink-0"
                >
                  <Trash2 className="w-3 h-3 text-gold" />
                  <span>Mevcut Bildirimleri Temizle</span>
                </button>
              </div>
            </div>
          </div>

          {/* 3. Desk Stand WakeLock & Haptics */}
          <div className="p-3.5 rounded-xl bg-[#090D14] border border-[#1E293B] space-y-2.5">
            <div className="font-semibold text-gold inline-flex items-center gap-1.5">
              <MonitorSmartphone className="w-3.5 h-3.5" />
              <span>3. Masa Modu &amp; Dokunsal Deneyim</span>
            </div>

            <label className="p-2.5 rounded-xl bg-[#111824] border border-[#1E293B] flex items-center justify-between gap-3 cursor-pointer">
              <div className="min-w-0">
                <div className="font-medium text-ink">Masa Modu (Ekranı Açık Tut · WakeLock)</div>
                <div className="text-[10px] text-muted">
                  Telefon/tablet masa standındayken canlı grafiğin kararmasını engeller.
                </div>
              </div>
              <input
                type="checkbox"
                data-testid="wakelock-toggle"
                checked={prefs.keepScreenAwake}
                onChange={(e) => updatePrefs({ keepScreenAwake: e.target.checked })}
                className="w-4 h-4 accent-[#D4A84B] shrink-0"
              />
            </label>

            <label className="p-2.5 rounded-xl bg-[#111824] border border-[#1E293B] flex items-center justify-between gap-3 cursor-pointer">
              <div className="min-w-0">
                <div className="font-medium text-ink inline-flex items-center gap-1.5">
                  <Vibrate className="w-3.5 h-3.5 text-gold" />
                  <span>Dokunsal Titreşim (Haptics)</span>
                </div>
                <div className="text-[10px] text-muted">
                  Emir, Spotlight ve Acil Durdur kaydırıcısında titreşim geri bildirimi verir.
                </div>
              </div>
              <input
                type="checkbox"
                checked={prefs.hapticsEnabled}
                onChange={(e) => updatePrefs({ hapticsEnabled: e.target.checked })}
                className="w-4 h-4 accent-[#D4A84B] shrink-0"
              />
            </label>
          </div>

          {/* 4. PIN / Biometric Security Lock */}
          <div className="p-3.5 rounded-xl bg-[#090D14] border border-[#1E293B] space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <span className="font-semibold text-gold inline-flex items-center gap-1.5">
                <Lock className="w-3.5 h-3.5" />
                <span>4. Kritik İşlem PIN Kilidi</span>
              </span>
              <label className="inline-flex items-center gap-1.5 text-[11px] text-ink cursor-pointer">
                <input
                  type="checkbox"
                  checked={prefs.pinLockEnabled}
                  onChange={(e) => updatePrefs({ pinLockEnabled: e.target.checked })}
                  className="accent-[#D4A84B]"
                />
                <span>{prefs.pinLockEnabled ? "Aktif" : "Kapalı"}</span>
              </label>
            </div>
            <p className="text-[11px] text-muted">
              Acil Durdur (Kill Switch) ve API anahtarı değişikliklerinden önce 4 haneli PIN doğrulaması ister.
            </p>
            <div className="flex items-center gap-2">
              <input
                type="password"
                inputMode="numeric"
                maxLength={4}
                value={pinInput}
                onChange={(e) => setPinInput(e.target.value.replace(/\D/g, "").slice(0, 4))}
                placeholder="4 haneli PIN (ör. 2580)"
                className="flex-1 h-9 px-3 rounded-xl bg-[#111824] border border-[#253349] font-mono text-xs text-ink outline-none"
              />
              <button
                type="button"
                onClick={handleSavePin}
                className="h-9 px-3 rounded-xl bg-[#151E2E] hover:bg-[#1E2A40] border border-gold/40 text-gold font-semibold"
              >
                PIN Kaydet
              </button>
            </div>
          </div>

          {/* Native Live OTA Status OR 1-Tap In-App Core Self-Updater */}
          {isNative ? (
            requiredCoreVersion > clientCoreVersion ? (
              <div className="p-3.5 rounded-xl bg-gold/15 border border-gold/60 space-y-2">
                <div className="font-semibold text-gold">
                  📲 Çekirdek Güncellemesi Mevcut (v{clientCoreVersion} → v{requiredCoreVersion})
                </div>
                <p className="text-[11px] text-muted">
                  Uygulamayı silmeden, mevcut ayarlarınızı koruyarak tek dokunuşla güncelleyebilirsiniz.
                </p>
                <button
                  type="button"
                  data-testid="ota-install-core-update-btn"
                  onClick={() => {
                    setCoreUpdateStatus("İndirme başlatılıyor...");
                    getNativeAndroidBridge()?.installCoreUpdate?.(APK_DIRECT_DOWNLOAD_URL);
                  }}
                  className="w-full h-10 rounded-xl bg-gold hover:bg-gold/90 text-[#080B0F] font-bold text-xs inline-flex items-center justify-center gap-1.5"
                >
                  <Download className="w-4 h-4" />
                  <span>📲 Çekirdek Güncellemesi Mevcut (Tek Tıkla Güncelle)</span>
                </button>
                {coreUpdateStatus && (
                  <div className="text-[11px] font-mono text-gold">{coreUpdateStatus}</div>
                )}
              </div>
            ) : (
              <div
                data-testid="ota-status-up-to-date"
                className="p-3 rounded-xl bg-long/10 border border-long/40 text-long font-semibold text-xs flex items-center justify-between gap-2"
              >
                <span>✅ Canlı Bulut Güncellemesi Aktif — APK Güncel</span>
                <span className="font-mono text-[10px] text-ink/80">Core v{clientCoreVersion}</span>
              </div>
            )
          ) : (
            <div className="p-3.5 rounded-xl bg-gold/10 border border-gold/40 flex flex-wrap items-center justify-between gap-2">
              <div className="min-w-0">
                <div className="font-semibold text-gold">📲 Quantum Edge Android APK</div>
                <div className="text-[11px] text-muted">
                  Tüm Android telefon, katlanabilir cihaz ve tabletlerle uyumlu imzalı paket.
                </div>
              </div>
              <div className="flex items-center gap-2">
                <Link
                  href="/indir"
                  onClick={() => setOpen(false)}
                  className="h-8 px-3 rounded-lg bg-[#0D121B] border border-gold/40 text-gold font-semibold inline-flex items-center gap-1"
                >
                  <span>QR &amp; Rehber</span>
                </Link>
                <a
                  href={APK_DIRECT_DOWNLOAD_URL}
                  className="h-8 px-3 rounded-lg bg-gold text-canvas font-bold inline-flex items-center gap-1"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>.APK İndir</span>
                </a>
              </div>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
