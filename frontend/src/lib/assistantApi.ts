import { api } from "@/lib/api";

export interface VisualSpotlightDirective {
  route: string;
  tab?: string | null;
  mobile_sheet?: string | null;
  drawer?: "strategy" | "trades" | "settings" | null;
  drawer_subtab?: "positions" | "accounts" | null;
  accordion_group?: 1 | 2 | 3 | 4 | 5 | null;
  expand_advanced_legacy?: boolean;
  open_veteran_tools?: boolean;
  open_mobile_settings?: boolean;
  target_id: string;
  title_tr: string;
  reason_tr: string;
}

export interface AssistantActionReceipt {
  action: string;
  status: string;
  label_tr: string;
  before?: string;
  after?: string;
}

export interface AssistantClientEffects {
  navigate_route?: string;
  select_tab?: string;
  select_symbol?: string;
  select_timeframe?: string;
  open_drawer?: "strategy" | "trades" | "settings" | null;
  set_size_mode?: "AUTO" | "LOT" | "USD" | null;
  set_lot_size?: number | null;
  auto_collapse_dock?: boolean;
  refresh_personal?: boolean;
  refresh_pro?: boolean;
}

export interface DiagnosticGateItem {
  id: string;
  label_tr: string;
  status: "PASS" | "WARN" | "BLOCKED";
  detail_tr: string;
}

export interface DiagnosticQuickFix {
  label_tr: string;
  kind: "command" | "spotlight";
  command?: string;
  spotlight?: VisualSpotlightDirective;
}

export interface AssistantDiagnosisReport {
  symbol: string;
  workspace: "PRO" | "PERSONAL" | "TEST";
  timeframe: string;
  overall_status: "READY" | "WAITING_SIGNAL" | "BLOCKED";
  headline_tr: string;
  summary_tr: string;
  gates: DiagnosticGateItem[];
  quick_fixes: DiagnosticQuickFix[];
  diagnosed_at: string;
}

export interface AssistantLearnedRule {
  id: string;
  rule_type: "ALIAS" | "PREFERENCE" | "CORRECTION" | "MACRO" | string;
  trigger_phrase: string;
  action_payload: Record<string, unknown>;
  scope: string;
  hit_count: number;
  active: boolean;
  updated_at: string;
}

export interface AssistantSmartChip {
  label: string;
  prompt: string;
  kind: string;
}

export interface AssistantHistoryMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  actions: AssistantActionReceipt[];
  spotlight: VisualSpotlightDirective | null;
  diagnosis: AssistantDiagnosisReport | null;
  undo_id: string | null;
  undone?: boolean;
  created_at: string;
}

export interface AssistantCommandResponse {
  mode: "EXECUTED" | "SPOTLIGHT" | "DIAGNOSIS" | "LEARNED" | "INFO";
  reply_tr: string;
  spoken_reply_tr: string;
  actions: AssistantActionReceipt[];
  client_effects: AssistantClientEffects | null;
  spotlight: VisualSpotlightDirective | null;
  diagnosis: AssistantDiagnosisReport | null;
  learned_rule: AssistantLearnedRule | null;
  undo_id: string | null;
  message: AssistantHistoryMessage;
  smart_chips: AssistantSmartChip[];
  provider: string;
}

export interface AssistantStateResponse {
  live_snapshot: {
    workspace: "PRO" | "PERSONAL" | "TEST";
    route: string;
    symbol: string;
    timeframe: string;
    pair_tier: string;
    is_quarantined: boolean;
    learned_rules_count: number;
  };
  smart_chips: AssistantSmartChip[];
  rules: AssistantLearnedRule[];
  history: AssistantHistoryMessage[];
  undo_stack: {
    id: string;
    summary_tr: string;
    undone: boolean;
    created_at: string;
  }[];
}

export interface UndoRedoResponse {
  ok: boolean;
  undo_id: string;
  undone: boolean;
  summary_tr: string;
  client_effects: AssistantClientEffects;
}

export const PENDING_SPOTLIGHT_KEY = "qe_pending_spotlight_v1";
export const PENDING_EFFECTS_KEY = "qe_pending_effects_v1";

export function triggerAndroidHaptic(kind: "spotlight" | "voice" | "execute" = "execute"): void {
  if (typeof window === "undefined") return;
  try {
    const win = window as unknown as {
      QuantumAndroid?: { triggerHaptic?: (t: string) => void };
    };
    win.QuantumAndroid?.triggerHaptic?.(kind);
    if (!win.QuantumAndroid && typeof navigator !== "undefined" && "vibrate" in navigator) {
      navigator.vibrate(kind === "spotlight" ? [25, 35, 25] : 18);
    }
  } catch {
    // ignore haptic errors on unsupported browsers
  }
}

export function openQuantumSpecialist(initialPrompt?: string): void {
  if (typeof window === "undefined") return;
  window.dispatchEvent(
    new CustomEvent("qe:open-specialist", {
      detail: { initialPrompt: initialPrompt || "" },
    })
  );
}

export function dispatchSpotlightDirective(directive: VisualSpotlightDirective): void {
  if (typeof window === "undefined") return;
  window.dispatchEvent(new CustomEvent("qe:trigger-spotlight", { detail: directive }));
}

export const assistantApi = {
  getState: (params: { route: string; symbol?: string; timeframe?: string }) => {
    const q = new URLSearchParams({
      route: params.route || "/",
      symbol: params.symbol || "XAUUSD",
      timeframe: params.timeframe || "15m",
    });
    return api.get<AssistantStateResponse>(`/api/assistant/state?${q.toString()}`);
  },
  sendCommand: (
    prompt: string,
    ui_context: { route: string; workspace?: string; active_tab?: string; symbol?: string; timeframe?: string }
  ) => api.post<AssistantCommandResponse>("/api/assistant/command", { prompt, ui_context }),
  diagnose: (payload: { symbol?: string; workspace: string; timeframe?: string; record_in_history?: boolean }) =>
    api.post<{ diagnosis: AssistantDiagnosisReport }>("/api/assistant/diagnose", payload),
  undo: (undoId: string) => api.post<UndoRedoResponse>(`/api/assistant/undo/${encodeURIComponent(undoId)}`),
  redo: (undoId: string) => api.post<UndoRedoResponse>(`/api/assistant/redo/${encodeURIComponent(undoId)}`),
  listMemory: () => api.get<{ rules: AssistantLearnedRule[]; count: number }>("/api/assistant/memory"),
  saveMemory: (payload: {
    rule_type: string;
    trigger_phrase: string;
    action_payload: Record<string, unknown>;
    scope?: string;
  }) => api.post<{ rule: AssistantLearnedRule }>("/api/assistant/memory", payload),
  deleteMemory: (ruleId: string) =>
    api.del<{ deleted: boolean; rule_id: string }>(`/api/assistant/memory/${encodeURIComponent(ruleId)}`),
  clearHistory: () => api.del<{ cleared: boolean }>("/api/assistant/history"),
  transcribeAudio: (audio_base64: string, mime_type: string = "audio/webm", locale: string = "tr") =>
    api.post<{ ok: boolean; text: string; provider: string; status: string; message_tr: string }>(
      "/api/assistant/transcribe",
      { audio_base64, mime_type, locale }
    ),
};
