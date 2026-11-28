import { api } from "@/lib/api";

export type AccountScope = "PRO" | "PERSONAL" | "TEST";
export type ExchangeId = "XM_MT5" | "BINANCE_FUTURES" | "BYBIT" | "OKX" | "PAPER";
export type IntensityPresetId = "SNIPER" | "BALANCED" | "ACTIVE";
export type StyleId = "SCALP" | "INTRADAY" | "SWING";
export type MarketScopeId = "ALL" | "CRYPTO" | "METALS" | "FOREX" | "INDICES" | "CUSTOM";
export type BudgetMode = "FIXED_USD" | "BALANCE_PCT";
export type RiskMode = "RISK_PCT" | "FIXED_MARGIN_USD";
export type PositionLimitMode = "GLOBAL" | "PER_PAIR";

export interface MaskedCredentials {
  has_api_key: boolean;
  api_key_masked: string;
  has_api_secret: boolean;
  mt5_login: string;
  mt5_server: string;
  has_mt5_password: boolean;
  sandbox: boolean;
}

export interface AccountProfile {
  account_id: string;
  scope: AccountScope;
  label: string;
  exchange: ExchangeId;
  is_autonomous_enabled: boolean;
  intensity_preset: IntensityPresetId;
  allowed_styles: StyleId[];
  market_scope: MarketScopeId;
  custom_symbols: string[];
  focus_pairs_only: boolean;
  budget_mode: BudgetMode;
  budget_value: number;
  risk_mode: RiskMode;
  risk_value: number;
  max_leverage: number | null;
  position_limit_mode: PositionLimitMode;
  position_limit_count: number | null;
  global_safety_cap: number | null;
  daily_loss_limit_pct: number | null;
  block_same_direction_duplicate: boolean;
  block_quarantined_pairs: boolean;
  news_shield_enabled: boolean;
  wallet_balance_usd: number;
  allocated_budget_usd: number;
  connection_status: string;
  connection_message: string;
  credentials_masked: MaskedCredentials;
  created_at: string;
  updated_at: string;
}

export interface AccountSymbolOption {
  symbol: string;
  display_name: string;
  asset_class: string;
}

export interface LiveOrderGuardStatus {
  live_orders_enabled: boolean;
  simulation_guard_active: boolean;
  mode: string;
  badge_tr: string;
  env_flag: string;
}

export interface AccountsListResponse {
  scope: AccountScope;
  accounts: AccountProfile[];
  symbols: AccountSymbolOption[];
  live_order_guard?: LiveOrderGuardStatus;
}

export interface AccountUpsertPayload {
  scope: AccountScope;
  label: string;
  exchange: ExchangeId;
  credentials: {
    api_key?: string;
    api_secret?: string;
    mt5_login?: string;
    mt5_password?: string;
    mt5_server?: string;
    sandbox?: boolean;
    wallet_balance_usd?: number;
  };
  is_autonomous_enabled: boolean;
  intensity_preset: IntensityPresetId;
  allowed_styles: StyleId[];
  market_scope: MarketScopeId;
  custom_symbols: string[];
  focus_pairs_only: boolean;
  budget_mode: BudgetMode;
  budget_value: number;
  risk_mode: RiskMode;
  risk_value: number;
  max_leverage: number | null;
  position_limit_mode: PositionLimitMode;
  position_limit_count: number | null;
  global_safety_cap: number | null;
  daily_loss_limit_pct: number | null;
  block_same_direction_duplicate: boolean;
  block_quarantined_pairs: boolean;
  news_shield_enabled: boolean;
  wallet_balance_usd?: number;
}

export const accountsApi = {
  list: (scope: AccountScope = "PRO") =>
    api.get<AccountsListResponse>(`/api/accounts?scope=${scope}`),
  create: (payload: AccountUpsertPayload) =>
    api.post<{ account: AccountProfile }>("/api/accounts", payload),
  update: (accountId: string, payload: AccountUpsertPayload) =>
    api.put<{ account: AccountProfile }>(`/api/accounts/${encodeURIComponent(accountId)}`, payload),
  remove: (accountId: string) =>
    api.del<{ deleted: boolean }>(`/api/accounts/${encodeURIComponent(accountId)}`),
  toggleAutonomy: (accountId: string, enabled: boolean) =>
    api.patch<{ account: AccountProfile }>(
      `/api/accounts/${encodeURIComponent(accountId)}/toggle-autonomy`,
      { enabled }
    ),
  testAccount: (accountId: string) =>
    api.post<{
      account: AccountProfile;
      test_result: { connected: boolean; balance_usd: number; message: string };
    }>(`/api/accounts/${encodeURIComponent(accountId)}/test`),
  testPreview: (exchange: ExchangeId, credentials: AccountUpsertPayload["credentials"]) =>
    api.post<{ connected: boolean; exchange: string; balance_usd: number; message: string }>(
      "/api/accounts/test-preview",
      { exchange, credentials }
    ),
};
