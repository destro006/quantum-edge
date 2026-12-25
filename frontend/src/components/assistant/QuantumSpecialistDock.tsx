"use client";

import {
  forwardRef,
  memo,
  useCallback,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
} from "react";
import { usePathname, useRouter } from "next/navigation";
import {
  BookmarkPlus,
  Brain,
  CheckCircle2,
  Eraser,
  MapPin,
  Maximize2,
  Mic,
  MicOff,
  Minimize2,
  Play,
  Redo2,
  Send,
  ShieldAlert,
  Sparkles,
  Stethoscope,
  Trash2,
  Undo2,
  Volume2,
  VolumeX,
  X,
} from "lucide-react";
import {
  assistantApi,
  dispatchSpotlightDirective,
  PENDING_EFFECTS_KEY,
  triggerAndroidHaptic,
  type AssistantClientEffects,
  type AssistantDiagnosisReport,
  type AssistantHistoryMessage,
  type AssistantLearnedRule,
  type AssistantSmartChip,
  type VisualSpotlightDirective,
} from "@/lib/assistantApi";
import { setSavedSizeDisplayMode } from "@/lib/lots";
import { useTerminalStore } from "@/store/useTerminalStore";
import { useSpecialistVoice } from "@/components/assistant/useSpecialistVoice";
import { useAuth } from "@/components/auth/AuthProvider";
import { InlineAiAuthGate } from "@/components/auth/InlineAiAuthGate";

export interface SpecialistInputHandle {
  focus: () => void;
  setText: (nextText: string) => void;
  clear: () => void;
}

const SpecialistInputBox = memo(
  forwardRef<
    SpecialistInputHandle,
    {
      busy: boolean;
      listening: boolean;
      transcribing: boolean;
      onToggleListening: () => void;
      onSubmitText: (text: string) => void;
    }
  >(function SpecialistInputBox(
    { busy, listening, transcribing, onToggleListening, onSubmitText },
    ref
  ) {
    const [localText, setLocalText] = useState("");
    const textareaRef = useRef<HTMLTextAreaElement | null>(null);
    const isComposingRef = useRef(false);

    useImperativeHandle(
      ref,
      () => ({
        focus: () => textareaRef.current?.focus(),
        setText: (nextText: string) => setLocalText(nextText),
        clear: () => setLocalText(""),
      }),
      []
    );

    const handleFormSubmit = (e: React.FormEvent) => {
      e.preventDefault();
      const trimmed = localText.trim();
      if (!trimmed || busy) return;
      setLocalText("");
      onSubmitText(trimmed);
    };

    return (
      <form
        onSubmit={handleFormSubmit}
        className="p-3 sm:p-3.5 border-t border-[#1E293B] bg-[#090D14] space-y-2 shrink-0"
      >
        <div className="flex items-end gap-2">
          <div className="relative flex-1 min-w-0">
            <textarea
              ref={textareaRef}
              data-testid="specialist-prompt-input"
              rows={2}
              value={localText}
              autoCorrect="off"
              autoComplete="off"
              spellCheck={false}
              autoCapitalize="sentences"
              enterKeyHint="send"
              onCompositionStart={() => {
                isComposingRef.current = true;
              }}
              onCompositionEnd={() => {
                isComposingRef.current = false;
              }}
              onChange={(e) => setLocalText(e.target.value)}
              onKeyDown={(e) => {
                // NEVER intercept Backspace, Delete, Unidentified, or Android IME composition (keyCode 229)
                if (
                  e.key === "Backspace" ||
                  e.key === "Delete" ||
                  e.key === "Unidentified" ||
                  e.keyCode === 229
                ) {
                  return;
                }
                if (
                  e.key === "Enter" &&
                  !e.shiftKey &&
                  !e.nativeEvent.isComposing &&
                  !isComposingRef.current &&
                  typeof window !== "undefined" &&
                  window.innerWidth >= 768
                ) {
                  e.preventDefault();
                  const trimmed = localText.trim();
                  if (trimmed && !busy) {
                    setLocalText("");
                    onSubmitText(trimmed);
                  }
                }
              }}
              placeholder="Türkçe yazın veya konuşun: 'Borsayı nasıl bağlarım?', 'Altın ne durumda?', 'Altın 5dk aç'..."
              className="w-full min-h-[56px] max-h-32 pl-3.5 pr-9 py-2.5 rounded-xl bg-[#111824] border border-[#253349] focus:border-gold text-base sm:text-sm text-ink placeholder:text-muted/75 outline-none resize-none leading-snug"
            />

            {localText.length > 0 && (
              <button
                type="button"
                data-testid="specialist-clear-input-btn"
                onClick={() => {
                  setLocalText("");
                  textareaRef.current?.focus();
                }}
                title="Metni Temizle"
                aria-label="Metni Temizle"
                className="absolute right-2 top-2 w-6 h-6 rounded-full bg-[#1B2638] hover:bg-[#26354D] border border-[#314463] text-muted hover:text-ink flex items-center justify-center transition-colors"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            )}
          </div>

          <button
            type="button"
            data-testid="specialist-mic-btn"
            onClick={onToggleListening}
            disabled={transcribing}
            title="Türkçe Sesli Emir (Mikrofon)"
            className={`h-[56px] w-12 rounded-xl border flex flex-col items-center justify-center gap-0.5 shrink-0 transition-all ${
              listening
                ? "bg-short/20 border-short text-short animate-pulse"
                : "bg-[#111824] hover:bg-[#192334] border-[#253349] text-gold"
            }`}
          >
            {listening ? <MicOff className="w-4 h-4" /> : <Mic className="w-4 h-4" />}
            <span className="text-[9px] font-semibold">Sesli</span>
          </button>

          <button
            type="submit"
            data-testid="specialist-send-btn"
            disabled={busy || !localText.trim()}
            className="h-[56px] px-4 rounded-xl bg-gold hover:bg-gold/90 disabled:opacity-40 text-canvas font-bold text-xs flex flex-col items-center justify-center gap-0.5 shrink-0 transition-colors"
          >
            <Send className="w-4 h-4" />
            <span className="text-[10px]">{busy ? "..." : "Uygula"}</span>
          </button>
        </div>
      </form>
    );
  })
);

export function QuantumSpecialistDock({
  activeSymbol,
  activeTimeframe,
  activeTab,
}: {
  activeSymbol: string;
  activeTimeframe: string;
  activeTab?: string;
}) {
  const router = useRouter();
  const pathname = usePathname() || "/";

  const { user } = useAuth();
  const [open, setOpen] = useState(false);
  const [wideMode, setWideMode] = useState(false);
  const [panelTab, setPanelTab] = useState<"chat" | "memory">("chat");
  const [busy, setBusy] = useState(false);

  const [messages, setMessages] = useState<AssistantHistoryMessage[]>([]);
  const [rules, setRules] = useState<AssistantLearnedRule[]>([]);
  const [smartChips, setSmartChips] = useState<AssistantSmartChip[]>([]);
  const [undoneIds, setUndoneIds] = useState<Record<string, boolean>>({});
  const [macroSavingForId, setMacroSavingForId] = useState<string | null>(null);
  const [macroNameInput, setMacroNameInput] = useState("");
  const [statusBanner, setStatusBanner] = useState<string | null>(null);

  const scrollEndRef = useRef<HTMLDivElement | null>(null);
  const inputBoxRef = useRef<SpecialistInputHandle | null>(null);

  const workspace = pathname.startsWith("/test")
    ? "TEST"
    : pathname.startsWith("/ozel")
      ? "PERSONAL"
      : "PRO";

  const dispatchImmediateViewEffects = useCallback(
    (effects: AssistantClientEffects) => {
      if (
        effects.set_size_mode === "AUTO" ||
        effects.set_size_mode === "LOT" ||
        effects.set_size_mode === "USD"
      ) {
        setSavedSizeDisplayMode(effects.set_size_mode);
      }
      if (typeof effects.set_lot_size === "number" && effects.set_lot_size > 0) {
        const targetSym = effects.select_symbol || activeSymbol;
        useTerminalStore.getState().setSelectedLot(targetSym, effects.set_lot_size);
        window.dispatchEvent(
          new CustomEvent("qe:set-lot-size", {
            detail: { symbol: targetSym, lotSize: effects.set_lot_size },
          })
        );
      }
    },
    [activeSymbol]
  );

  const applyClientEffects = useCallback(
    (effects: AssistantClientEffects | null | undefined) => {
      if (!effects) return;
      dispatchImmediateViewEffects(effects);
      const destRoute = effects.navigate_route || pathname;
      if (destRoute && destRoute !== pathname) {
        try {
          window.sessionStorage.setItem(PENDING_EFFECTS_KEY, JSON.stringify(effects));
        } catch {
          // ignore
        }
        router.push(destRoute);
        return;
      }
      window.dispatchEvent(new CustomEvent("qe:specialist-effects", { detail: effects }));
    },
    [dispatchImmediateViewEffects, pathname, router]
  );

  // Resume pending effects after cross-route navigation
  useEffect(() => {
    try {
      const raw = window.sessionStorage.getItem(PENDING_EFFECTS_KEY);
      if (!raw) return;
      const eff = JSON.parse(raw) as AssistantClientEffects;
      if (!eff.navigate_route || eff.navigate_route === pathname) {
        window.sessionStorage.removeItem(PENDING_EFFECTS_KEY);
        window.setTimeout(() => {
          dispatchImmediateViewEffects(eff);
          window.dispatchEvent(new CustomEvent("qe:specialist-effects", { detail: eff }));
        }, 80);
      }
    } catch {
      // ignore
    }
  }, [dispatchImmediateViewEffects, pathname]);

  const hydrateSpecialist = useCallback(async () => {
    if (!user) return; // guests see the embedded membership form; the assistant API is member-only
    try {
      const st = await assistantApi.getState({
        route: pathname,
        symbol: activeSymbol,
        timeframe: activeTimeframe,
      });
      setMessages(st.history || []);
      setRules(st.rules || []);
      setSmartChips(st.smart_chips || []);
      const map: Record<string, boolean> = {};
      for (const u of st.undo_stack || []) {
        map[u.id] = Boolean(u.undone);
      }
      setUndoneIds(map);
    } catch {
      // ignore transient error
    }
  }, [activeSymbol, activeTimeframe, pathname, user]);

  useEffect(() => {
    if (open) {
      void hydrateSpecialist();
      window.setTimeout(() => inputBoxRef.current?.focus(), 60);
    }
  }, [open, hydrateSpecialist]);

  useEffect(() => {
    if (open && panelTab === "chat") {
      scrollEndRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [messages.length, open, panelTab]);

  // Global keyboard shortcut (Ctrl+K / Cmd+K) & custom event opener — strictly guarded for Android/IME inputs
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (
        e.key === "Backspace" ||
        e.key === "Delete" ||
        e.key === "Unidentified" ||
        e.keyCode === 229
      ) {
        return;
      }
      const target = e.target as HTMLElement | null;
      const isEditable =
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        Boolean(target?.isContentEditable);
      if (isEditable && !(e.ctrlKey || e.metaKey)) {
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setOpen((v) => !v);
      }
    };
    const onOpenEvt = (ev: Event) => {
      const custom = ev as CustomEvent<{ initialPrompt?: string }>;
      setOpen(true);
      setPanelTab("chat");
      if (custom.detail?.initialPrompt) {
        window.setTimeout(() => {
          inputBoxRef.current?.setText(custom.detail.initialPrompt!);
          inputBoxRef.current?.focus();
        }, 40);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("qe:open-specialist", onOpenEvt);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("qe:open-specialist", onOpenEvt);
    };
  }, []);

  const executePromptRef = useRef<(text: string) => Promise<void>>(async () => {});
  const toggleListeningRef = useRef<() => void>(() => {});

  const {
    listening,
    transcribing,
    interimText,
    ttsEnabled,
    toggleTts,
    toggleListening,
    speakTurkish,
  } = useSpecialistVoice({
    onFinalTranscript: (spokenText, autoSubmit) => {
      if (autoSubmit && spokenText.trim()) {
        inputBoxRef.current?.clear();
        void executePromptRef.current(spokenText.trim());
      } else {
        inputBoxRef.current?.setText(spokenText);
      }
    },
    onVoiceError: (errTr) => {
      setStatusBanner(errTr);
      window.setTimeout(() => setStatusBanner(null), 4000);
    },
  });

  toggleListeningRef.current = toggleListening;
  const stableToggleListening = useCallback(() => {
    toggleListeningRef.current();
  }, []);
  const stableSubmitText = useCallback((txt: string) => {
    void executePromptRef.current(txt);
  }, []);

  const handleTriggerSpotlight = useCallback((sp: VisualSpotlightDirective, delayMs = 200) => {
    // Auto-collapse dock smoothly (~200-250ms) so user immediately sees the highlighted target unobstructed
    window.setTimeout(() => {
      setOpen(false);
      window.setTimeout(() => {
        dispatchSpotlightDirective(sp);
      }, 60);
    }, delayMs);
  }, []);

  const submitCommand = useCallback(
    async (rawText: string) => {
      const text = rawText.trim();
      if (!text || busy) return;
      setBusy(true);

      const optimisticUser: AssistantHistoryMessage = {
        id: `local-u-${Date.now()}`,
        role: "user",
        content: text,
        actions: [],
        spotlight: null,
        diagnosis: null,
        undo_id: null,
        created_at: new Date().toISOString(),
      };
      setMessages((prev) => [...prev, optimisticUser]);

      try {
        const res = await assistantApi.sendCommand(text, {
          route: pathname,
          workspace,
          active_tab: activeTab || "terminal",
          symbol: activeSymbol,
          timeframe: activeTimeframe,
        });

        setMessages((prev) => [...prev, res.message]);
        if (res.smart_chips?.length) setSmartChips(res.smart_chips);
        if (res.learned_rule) {
          const freshMem = await assistantApi.listMemory();
          setRules(freshMem.rules || []);
        }
        if (res.undo_id) {
          setUndoneIds((prev) => ({ ...prev, [res.undo_id!]: false }));
        }

        speakTurkish(res.spoken_reply_tr || res.reply_tr);
        triggerAndroidHaptic(res.mode === "SPOTLIGHT" ? "spotlight" : "execute");

        if (res.client_effects) {
          applyClientEffects(res.client_effects);
        }
        if (res.mode === "SPOTLIGHT" && res.spotlight) {
          handleTriggerSpotlight(res.spotlight, 200);
        } else if (res.client_effects?.auto_collapse_dock) {
          window.setTimeout(() => {
            setOpen(false);
          }, 250);
        }
      } catch (err) {
        setStatusBanner(err instanceof Error ? err.message : "Komut işlenemedi.");
        window.setTimeout(() => setStatusBanner(null), 4000);
      } finally {
        setBusy(false);
      }
    },
    [
      activeSymbol,
      activeTab,
      activeTimeframe,
      applyClientEffects,
      busy,
      handleTriggerSpotlight,
      pathname,
      speakTurkish,
      workspace,
    ]
  );

  executePromptRef.current = submitCommand;

  const handleClearHistory = useCallback(async () => {
    try {
      await assistantApi.clearHistory();
      setMessages([]);
      setStatusBanner("Sohbet geçmişi temizlendi.");
      window.setTimeout(() => setStatusBanner(null), 2400);
    } catch {
      setMessages([]);
    }
  }, []);

  const handleQuickDiagnose = async () => {
    if (busy) return;
    setBusy(true);
    setPanelTab("chat");
    try {
      const res = await assistantApi.diagnose({
        symbol: activeSymbol,
        workspace,
        timeframe: activeTimeframe,
        record_in_history: true,
      });
      const d = res.diagnosis;
      const msg: AssistantHistoryMessage = {
        id: `diag-${Date.now()}`,
        role: "assistant",
        content: `${d.headline_tr} — ${d.summary_tr}`,
        actions: [],
        spotlight: null,
        diagnosis: d,
        undo_id: null,
        created_at: d.diagnosed_at,
      };
      setMessages((prev) => [...prev, msg]);
      speakTurkish(d.headline_tr);
    } catch {
      setStatusBanner("Teşhis çalıştırılamadı.");
      window.setTimeout(() => setStatusBanner(null), 3500);
    } finally {
      setBusy(false);
    }
  };

  const handleUndoRedo = async (undoId: string, isCurrentlyUndone: boolean) => {
    if (busy) return;
    setBusy(true);
    try {
      const res = isCurrentlyUndone ? await assistantApi.redo(undoId) : await assistantApi.undo(undoId);
      setUndoneIds((prev) => ({ ...prev, [undoId]: res.undone }));
      applyClientEffects(res.client_effects);
      setStatusBanner(res.summary_tr);
      window.setTimeout(() => setStatusBanner(null), 3500);
      speakTurkish(res.summary_tr);
    } catch (err) {
      setStatusBanner(err instanceof Error ? err.message : "Geri alma işlemi başarısız.");
    } finally {
      setBusy(false);
    }
  };

  const handleSaveMacroShortcut = async (msgId: string) => {
    const cleanLabel = macroNameInput.trim();
    if (!cleanLabel) return;
    setMacroSavingForId(null);
    setMacroNameInput("");
    await submitCommand(`Bu işlemleri '${cleanLabel}' kısayolu olarak kaydet`);
  };

  const handleDeleteRule = async (ruleId: string) => {
    try {
      await assistantApi.deleteMemory(ruleId);
      setRules((prev) => prev.filter((r) => r.id !== ruleId));
    } catch {
      // ignore
    }
  };

  const renderDiagnosisCard = (diag: AssistantDiagnosisReport) => (
    <div
      data-testid="specialist-diagnosis-card"
      className="mt-2.5 rounded-xl bg-[#080B11] border border-[#223047] p-3 space-y-2.5 text-xs"
    >
      <div className="flex items-center justify-between gap-2">
        <span className="font-semibold text-gold">{diag.headline_tr}</span>
        <span
          className={`px-2 py-0.5 rounded-full font-mono text-[10px] font-bold border ${
            diag.overall_status === "READY"
              ? "bg-long/15 border-long/50 text-long"
              : diag.overall_status === "BLOCKED"
                ? "bg-short/15 border-short/50 text-short"
                : "bg-gold/15 border-gold/50 text-gold"
          }`}
        >
          {diag.overall_status === "READY"
            ? "HAZIR"
            : diag.overall_status === "BLOCKED"
              ? "ENGELLİ"
              : "KURULUM BEKLİYOR"}
        </span>
      </div>

      <div className="space-y-1.5">
        {diag.gates.map((g) => (
          <div
            key={g.id}
            className="p-2 rounded-lg bg-[#0D131D] border border-[#1B2536] flex items-start justify-between gap-2"
          >
            <div className="min-w-0">
              <div className="font-medium text-ink">{g.label_tr}</div>
              <div className="text-[11px] text-muted leading-snug mt-0.5">{g.detail_tr}</div>
            </div>
            <span
              className={`px-1.5 py-0.5 rounded text-[10px] font-mono font-bold shrink-0 ${
                g.status === "PASS"
                  ? "bg-long/15 text-long"
                  : g.status === "BLOCKED"
                    ? "bg-short/15 text-short"
                    : "bg-gold/15 text-gold"
              }`}
            >
              {g.status === "PASS" ? "GEÇTİ" : g.status === "BLOCKED" ? "ENGEL" : "İZLE"}
            </span>
          </div>
        ))}
      </div>

      {diag.quick_fixes?.length > 0 && (
        <div className="flex flex-wrap gap-1.5 pt-1">
          {diag.quick_fixes.map((fx, i) => (
            <button
              key={`${fx.label_tr}-${i}`}
              type="button"
              onClick={() => {
                if (fx.kind === "spotlight" && fx.spotlight) {
                  handleTriggerSpotlight(fx.spotlight);
                } else if (fx.command) {
                  void submitCommand(fx.command);
                }
              }}
              className="h-8 px-3 rounded-lg bg-gold/15 hover:bg-gold/25 border border-gold/50 text-gold text-[11px] font-semibold inline-flex items-center gap-1.5"
            >
              {fx.kind === "spotlight" ? <MapPin className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              <span>{fx.label_tr}</span>
            </button>
          ))}
        </div>
      )}
    </div>
  );

  if (!open) return null;

  return (
    <div
      style={{ paddingTop: "max(var(--qe-safe-top, 0px), 36px)" }}
      className="fixed inset-0 z-[80] bg-black/65 sm:bg-black/35 backdrop-blur-[2px] flex items-end sm:items-stretch justify-end sm:!pt-0"
      onClick={() => setOpen(false)}
    >
      <section
        data-testid="quantum-specialist-dock"
        onClick={(e) => e.stopPropagation()}
        className={`w-full ${
          wideMode ? "sm:w-[min(720px,96vw)]" : "sm:w-[min(520px,94vw)]"
        } h-full sm:h-[calc(100dvh-24px-var(--qe-safe-top)-var(--qe-safe-bottom))] sm:mt-[calc(12px+var(--qe-safe-top))] sm:mb-[calc(12px+var(--qe-safe-bottom))] sm:mr-3 rounded-t-2xl sm:rounded-2xl bg-[#0D121B] border-t sm:border border-[#263349] shadow-[0_24px_64px_rgba(0,0,0,0.8)] flex flex-col overflow-hidden pb-[var(--qe-safe-bottom)] sm:pb-0 transition-all duration-200`}
      >
        {/* Mobile Drag Pill */}
        <div className="sm:hidden w-10 h-1 rounded-full bg-[#2B384E] mx-auto mt-2 shrink-0" />

        {/* Safe Sticky Top Header */}
        <header
          data-testid="specialist-safe-header"
          className="sticky top-0 z-10 px-3.5 sm:px-4 py-2.5 sm:py-3 border-b border-[#1E293B] bg-[#090D14] flex items-center justify-between gap-2 shrink-0"
        >
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="w-8 h-8 rounded-xl bg-gold/15 border border-gold/50 flex items-center justify-center shrink-0">
              <Sparkles className="w-4 h-4 text-gold" />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-1.5 flex-wrap">
                <h2 className="text-sm font-bold text-ink truncate">✨ Quantum Uzman</h2>
                <span className="px-1.5 py-0.5 rounded bg-long/15 border border-long/40 text-[10px] font-mono text-long">
                  {activeSymbol} · {activeTimeframe.toUpperCase()}
                </span>
              </div>
              <p className="text-[11px] text-muted truncate">
                Canlı Sistem Hakimi · Doğrudan İcra · Görsel Spotlight
              </p>
            </div>
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            {messages.length > 0 && (
              <button
                type="button"
                data-testid="specialist-clear-history-btn"
                onClick={() => void handleClearHistory()}
                title="Sohbeti Temizle"
                className="h-8 px-2.5 rounded-lg bg-[#111824] hover:bg-[#182232] border border-[#1E293B] text-muted hover:text-ink text-[11px] font-medium inline-flex items-center gap-1"
              >
                <Eraser className="w-3.5 h-3.5 text-gold" />
                <span className="hidden xs:inline sm:inline">Sohbeti Temizle</span>
              </button>
            )}

            <button
              type="button"
              data-testid="specialist-tts-toggle"
              onClick={toggleTts}
              title={ttsEnabled ? "Sesli Yanıt Açık" : "Sesli Yanıt Kapalı"}
              className={`h-8 px-2 rounded-lg border text-[11px] font-medium inline-flex items-center gap-1 ${
                ttsEnabled
                  ? "bg-gold/15 border-gold/50 text-gold"
                  : "bg-[#111824] border-[#1E293B] text-muted hover:text-ink"
              }`}
            >
              {ttsEnabled ? <Volume2 className="w-3.5 h-3.5" /> : <VolumeX className="w-3.5 h-3.5" />}
              <span className="hidden md:inline">{ttsEnabled ? "Ses Açık" : "Sessiz"}</span>
            </button>

            <button
              type="button"
              data-testid="specialist-wide-toggle"
              onClick={() => setWideMode((v) => !v)}
              title={wideMode ? "Standart Görünüm" : "Geniş Görünüm (720px)"}
              className="hidden sm:inline-flex h-8 w-8 rounded-lg bg-[#111824] hover:bg-[#182232] border border-[#1E293B] text-muted hover:text-ink items-center justify-center"
            >
              {wideMode ? <Minimize2 className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
            </button>

            <button
              type="button"
              data-testid="specialist-close-btn"
              onClick={() => setOpen(false)}
              className="h-8 px-2.5 rounded-lg bg-[#111824] hover:bg-[#182232] border border-[#1E293B] text-muted hover:text-ink text-[11px] font-semibold inline-flex items-center justify-center gap-1"
              aria-label="Kapat"
            >
              <X className="w-4 h-4" />
              <span className="sm:hidden">Kapat</span>
            </button>
          </div>
        </header>
        {!user ? (
          <div className="flex-1 overflow-y-auto p-3 sm:p-4">
            <InlineAiAuthGate title="✨ Quantum Uzman AI üyelere açık" />
          </div>
        ) : (<>

        {/* Sub-Navigation Bar: Chat + Quick Diagnose + Learned Memory */}
        <div className="px-4 py-2 border-b border-[#1E293B] bg-[#0B1018] flex flex-wrap items-center justify-between gap-2 shrink-0">
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setPanelTab("chat")}
              className={`h-8 px-3 rounded-lg border text-xs font-semibold transition-colors ${
                panelTab === "chat"
                  ? "bg-[#151E2E] border-gold text-gold"
                  : "bg-transparent border-transparent text-muted hover:text-ink"
              }`}
            >
              💬 Komut &amp; İcra
            </button>
            <button
              type="button"
              data-testid="specialist-memory-tab"
              onClick={() => setPanelTab("memory")}
              className={`h-8 px-3 rounded-lg border text-xs font-semibold inline-flex items-center gap-1.5 transition-colors ${
                panelTab === "memory"
                  ? "bg-[#151E2E] border-gold text-gold"
                  : "bg-transparent border-transparent text-muted hover:text-ink"
              }`}
            >
              <Brain className="w-3.5 h-3.5" />
              <span>Öğrendiklerim ({rules.length})</span>
            </button>
          </div>

          <button
            type="button"
            data-testid="specialist-diagnose-btn"
            onClick={() => void handleQuickDiagnose()}
            disabled={busy}
            className="h-8 px-3 rounded-lg bg-long/15 hover:bg-long/25 border border-long/40 text-long text-xs font-semibold inline-flex items-center gap-1.5 disabled:opacity-50"
          >
            <Stethoscope className="w-3.5 h-3.5" />
            <span>Ekranı Teşhis Et</span>
          </button>
        </div>

        {statusBanner && (
          <div className="px-4 py-2 bg-gold/15 border-b border-gold/40 text-xs text-gold font-medium flex items-center justify-between gap-2 shrink-0">
            <span>{statusBanner}</span>
            <button type="button" onClick={() => setStatusBanner(null)} className="text-gold/80 hover:text-gold">
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        )}

        {panelTab === "memory" ? (
          <div className="flex-1 overflow-y-auto p-4 space-y-3 text-xs">
            <div className="p-3.5 rounded-xl bg-[#090D14] border border-[#1E293B] space-y-1">
              <div className="font-semibold text-gold">Kalıcı Uzman Hafızası (3 Yönlü Öğrenme)</div>
              <p className="text-muted leading-relaxed">
                &ldquo;Bundan sonra altın dediğimde 5dk aç&rdquo; gibi kurallarınız, kaydettiğiniz çok adımlı kısayollar
                ve Geri Al sonrası 90 saniye içinde yaptığınız düzeltmeler kalıcı olarak saklanır.
              </p>
            </div>

            {rules.length === 0 ? (
              <div className="p-6 rounded-xl bg-[#090D14] border border-[#1E293B] text-center text-muted">
                Henüz kayıtlı özel kural veya kısayol yok. Sohbetten &ldquo;Bundan sonra...&rdquo; diyerek öğretebilirsiniz.
              </div>
            ) : (
              <div className="space-y-2">
                {rules.map((r) => {
                  const label = String((r.action_payload?.label as string) || r.trigger_phrase);
                  return (
                    <div
                      key={r.id}
                      data-testid={`learned-rule-${r.id}`}
                      className="p-3 rounded-xl bg-[#090D14] border border-[#1E293B] flex items-center justify-between gap-3"
                    >
                      <div className="min-w-0 space-y-1">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="px-2 py-0.5 rounded bg-gold/15 border border-gold/40 font-mono text-[10px] text-gold font-bold">
                            {r.rule_type}
                          </span>
                          <span className="font-semibold text-ink truncate">{label}</span>
                          <span className="text-[10px] font-mono text-muted">({r.hit_count} kullanım)</span>
                        </div>
                        <div className="text-[11px] font-mono text-muted truncate">
                          Tetikleyici: &ldquo;{r.trigger_phrase}&rdquo;
                        </div>
                      </div>

                      <div className="flex items-center gap-1.5 shrink-0">
                        {r.rule_type === "MACRO" && (
                          <button
                            type="button"
                            onClick={() => {
                              setPanelTab("chat");
                              void submitCommand(r.trigger_phrase);
                            }}
                            className="h-8 px-2.5 rounded-lg bg-long/15 border border-long/40 text-long text-[11px] font-semibold inline-flex items-center gap-1"
                          >
                            <Play className="w-3 h-3" />
                            <span>Çalıştır</span>
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => void handleDeleteRule(r.id)}
                          className="h-8 w-8 rounded-lg bg-[#111824] hover:bg-short/15 border border-[#1E293B] text-muted hover:text-short inline-flex items-center justify-center"
                          aria-label="Kuralı Sil"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        ) : (
          <>
            {/* Conversation Stream */}
            <div className="flex-1 overflow-y-auto p-4 space-y-3.5">
              {messages.length === 0 && (
                <div className="p-4 rounded-2xl bg-[#090D14] border border-[#1E293B] space-y-2.5 text-xs">
                  <div className="text-sm font-semibold text-gold flex items-center gap-2">
                    <Sparkles className="w-4 h-4" />
                    <span>Merhaba! Ben Quantum Uzman.</span>
                  </div>
                  <p className="text-muted leading-relaxed">
                    Menü tarif etmek yerine güvenli tüm işlemleri doğrudan uygularım. Tek cümlede birden fazla emir
                    verebilirsiniz: <span className="text-ink">&ldquo;Altına geç, 5 dakikalığa al, EMA 55 ve Bollinger ekle&rdquo;</span>.
                    Şifre veya risk kilidi gerektiren durumlarda ise ilgili kontrolü ekranda altın çerçeveyle işaretlerim.
                  </p>
                </div>
              )}

              {messages.map((m) => {
                const isUser = m.role === "user";
                const isUndone = m.undo_id ? Boolean(undoneIds[m.undo_id]) : false;
                return (
                  <div key={m.id} className={`flex ${isUser ? "justify-end" : "justify-start"}`}>
                    <div
                      className={`max-w-[92%] rounded-2xl p-3.5 text-xs sm:text-[13px] leading-relaxed ${
                        isUser
                          ? "bg-gold/15 border border-gold/45 text-ink"
                          : "bg-[#111826] border border-[#223047] text-ink w-full"
                      }`}
                    >
                      <div className="whitespace-pre-wrap">{m.content}</div>

                      {/* Executed Multi-Step Receipt Cards */}
                      {m.actions && m.actions.length > 0 && (
                        <div className="mt-2.5 space-y-1.5">
                          {m.actions.map((act, idx) => (
                            <div
                              key={`${m.id}-act-${idx}`}
                              data-testid="specialist-action-receipt"
                              className="p-2.5 rounded-xl bg-[#090D14] border border-[#1E293B] flex items-start justify-between gap-2 text-xs"
                            >
                              <div className="min-w-0">
                                <div className="font-semibold text-long flex items-center gap-1.5">
                                  <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                                  <span>{act.label_tr}</span>
                                </div>
                                {(act.before || act.after) && (
                                  <div className="text-[11px] font-mono text-muted mt-0.5 break-words">
                                    {act.before ? `${act.before} → ` : ""}
                                    <span className="text-ink font-semibold">{act.after}</span>
                                  </div>
                                )}
                              </div>
                              <span className="px-1.5 py-0.5 rounded bg-long/15 text-long font-mono text-[10px] shrink-0">
                                UYGULANDI
                              </span>
                            </div>
                          ))}

                          {/* Undo / Redo & Save Macro Strip */}
                          {m.undo_id && (
                            <div className="pt-1.5 flex flex-wrap items-center gap-2">
                              <button
                                type="button"
                                data-testid={isUndone ? "specialist-redo-btn" : "specialist-undo-btn"}
                                onClick={() => void handleUndoRedo(m.undo_id!, isUndone)}
                                disabled={busy}
                                className={`h-8 px-3 rounded-lg border text-xs font-semibold inline-flex items-center gap-1.5 ${
                                  isUndone
                                    ? "bg-gold/15 border-gold/50 text-gold"
                                    : "bg-[#090D14] hover:bg-[#162030] border-[#26354D] text-ink"
                                }`}
                              >
                                {isUndone ? (
                                  <>
                                    <Redo2 className="w-3.5 h-3.5" />
                                    <span>↪️ İleri Al</span>
                                  </>
                                ) : (
                                  <>
                                    <Undo2 className="w-3.5 h-3.5 text-gold" />
                                    <span>↩️ Geri Al</span>
                                  </>
                                )}
                              </button>

                              <button
                                type="button"
                                onClick={() =>
                                  setMacroSavingForId(macroSavingForId === m.id ? null : m.id)
                                }
                                className="h-8 px-3 rounded-lg bg-[#090D14] hover:bg-[#162030] border border-[#26354D] text-muted hover:text-gold text-xs font-medium inline-flex items-center gap-1.5"
                              >
                                <BookmarkPlus className="w-3.5 h-3.5" />
                                <span>Kısayol Kaydet</span>
                              </button>
                            </div>
                          )}

                          {macroSavingForId === m.id && (
                            <div className="pt-1.5 flex items-center gap-1.5">
                              <input
                                value={macroNameInput}
                                onChange={(e) => setMacroNameInput(e.target.value)}
                                placeholder="Kısayol adı (ör. Sabah Kurulumum)"
                                className="flex-1 h-8 px-2.5 rounded-lg bg-[#090D14] border border-gold/50 text-xs text-ink outline-none"
                              />
                              <button
                                type="button"
                                onClick={() => void handleSaveMacroShortcut(m.id)}
                                className="h-8 px-3 rounded-lg bg-gold text-canvas text-xs font-bold"
                              >
                                Kaydet
                              </button>
                            </div>
                          )}
                        </div>
                      )}

                      {/* Spotlight Replay Card */}
                      {m.spotlight && (
                        <div className="mt-2.5 p-2.5 rounded-xl bg-gold/10 border border-gold/40 flex items-center justify-between gap-2">
                          <div className="flex items-center gap-2 min-w-0">
                            <ShieldAlert className="w-4 h-4 text-gold shrink-0" />
                            <span className="text-xs font-semibold text-gold truncate">
                              {m.spotlight.title_tr}
                            </span>
                          </div>
                          <button
                            type="button"
                            data-testid="specialist-replay-spotlight-btn"
                            onClick={() => handleTriggerSpotlight(m.spotlight!)}
                            className="h-8 px-3 rounded-lg bg-gold text-canvas text-xs font-bold inline-flex items-center gap-1 shrink-0"
                          >
                            <MapPin className="w-3.5 h-3.5" />
                            <span>Yeri Tekrar Göster</span>
                          </button>
                        </div>
                      )}

                      {/* Diagnostic Report Card */}
                      {m.diagnosis && renderDiagnosisCard(m.diagnosis)}
                    </div>
                  </div>
                );
              })}

              <div ref={scrollEndRef} />
            </div>

            {/* Personalized Smart Chips */}
            {smartChips.length > 0 && (
              <div className="px-4 py-2 border-t border-[#1A2434] bg-[#0A0F17] flex items-center gap-1.5 overflow-x-auto no-scrollbar shrink-0">
                {smartChips.map((chip) => (
                  <button
                    key={chip.label}
                    type="button"
                    onClick={() => void submitCommand(chip.prompt)}
                    disabled={busy}
                    className="h-7 px-2.5 rounded-full bg-[#131C2B] hover:bg-[#1B273B] border border-[#26354D] hover:border-gold/50 text-[11px] font-medium text-ink whitespace-nowrap shrink-0 transition-colors"
                  >
                    {chip.label}
                  </button>
                ))}
              </div>
            )}

            {/* Live Voice Waveform & Interim Transcript Banner */}
            {(listening || transcribing || interimText) && (
              <div
                data-testid="specialist-voice-banner"
                className="px-4 py-2 bg-gold/15 border-t border-gold/40 flex items-center justify-between gap-3 text-xs text-gold shrink-0"
              >
                <div className="flex items-center gap-2 min-w-0">
                  <div className="flex items-end gap-0.5 h-3.5 shrink-0" aria-hidden="true">
                    <span className="w-1 h-2 bg-gold rounded-full animate-bounce" />
                    <span className="w-1 h-3.5 bg-gold rounded-full animate-pulse" />
                    <span className="w-1 h-2.5 bg-gold rounded-full animate-bounce" />
                  </div>
                  <span className="truncate font-medium">
                    {interimText || (transcribing ? "Ses çözümleniyor..." : "Dinleniyor...")}
                  </span>
                </div>
                {listening && (
                  <button
                    type="button"
                    onClick={toggleListening}
                    className="px-2 py-0.5 rounded bg-gold text-canvas font-bold text-[11px] shrink-0"
                  >
                    Bitir
                  </button>
                )}
              </div>
            )}

            {/* Isolated Memoized Input Bar (Immune to 1s WebSocket Re-renders & Android IME Bugs) */}
            <SpecialistInputBox
              ref={inputBoxRef}
              busy={busy}
              listening={listening}
              transcribing={transcribing}
              onToggleListening={stableToggleListening}
              onSubmitText={stableSubmitText}
            />
          </>
        )}
        </>)}
      </section>
    </div>
  );
}
