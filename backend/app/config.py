"""Application configuration and runtime settings."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent
_RUNTIME_BRAIN_DB_OVERRIDE: str = ""


def set_runtime_brain_db_override(path: str) -> None:
    """Allows `disk_guard` to seamlessly redirect `settings.brain_db_path` to `/tmp/rescue_brain/clean.db` if `/data` is unmounted/full."""
    global _RUNTIME_BRAIN_DB_OVERRIDE
    _RUNTIME_BRAIN_DB_OVERRIDE = (path or "").strip()


def get_runtime_brain_db_override() -> str:
    return _RUNTIME_BRAIN_DB_OVERRIDE


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR.parent / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # AI APIs (optional — local FinLexicon fallback works out-of-the-box)
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    xai_api_key: str = ""
    custom_x_watchlist: str = "@Tier10k, @WalterBloomberg, @WatcherGuru, @federalreserve, XAUUSD, Powell, CPI"
    mobile_hide_idle_bar: bool = False
    mobile_shock_alerts: bool = True

    # Optional Real-Time Spot FX / Metals / Indices APIs (Priority 2 before keyless Swissquote Spot)
    twelvedata_api_key: str = ""
    finnhub_api_key: str = ""

    # Storage & Service URLs
    database_url: str = ""
    data_dir: str = ""
    database_path: str = str(BASE_DIR / "data" / "quantum_edge.db")
    whatsapp_bridge_url: str = "http://127.0.0.1:3001"
    backend_host: str = "127.0.0.1"
    backend_port: int = 8000
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    allowed_origins: str = ""

    @property
    def resolved_cors_origins(self) -> tuple[list[str], bool]:
        """Parse ALLOWED_ORIGINS + CORS_ORIGINS, enabling wildcard regex fallback when `*` or unset."""
        raw_parts = [
            o.strip()
            for o in f"{self.allowed_origins},{self.cors_origins}".split(",")
            if o.strip()
        ]
        allow_all = (not self.allowed_origins.strip()) or ("*" in raw_parts)
        explicit = [o for o in raw_parts if o != "*"]
        if not explicit:
            explicit = ["http://localhost:3000", "http://127.0.0.1:3000"]
        return explicit, allow_all

    @property
    def resolved_data_dir(self) -> Path:
        if self.data_dir.strip():
            return Path(self.data_dir.strip())
        return Path(self.database_path).parent

    @property
    def brain_db_path(self) -> str:
        if _RUNTIME_BRAIN_DB_OVERRIDE:
            return _RUNTIME_BRAIN_DB_OVERRIDE
        return str(self.resolved_data_dir / "quantum_brain.db")

    @property
    def ephemeral_candles_db_path(self) -> str:
        """Heavy OHLCV, Bootcamp & Derivatives caches live in `/tmp/qe_candles.db` (never on `/data`!)."""
        from app.core.volume_guard import resolve_ephemeral_candles_db_path

        return str(resolve_ephemeral_candles_db_path())

    def model_post_init(self, _context) -> None:
        if self.data_dir.strip():
            default_path = str(BASE_DIR / "data" / "quantum_edge.db")
            if self.database_path in (default_path, "/app/backend/data/quantum_edge.db"):
                self.database_path = str(Path(self.data_dir.strip()) / "quantum_edge.db")

    # Optional Meta WhatsApp Cloud API
    meta_wa_token: str = ""
    meta_wa_phone_id: str = ""

    # Optional CCXT Crypto Execution
    ccxt_exchange: str = "binance"
    ccxt_api_key: str = ""
    ccxt_api_secret: str = ""
    ccxt_sandbox: bool = True

    # Optional XM / MetaTrader 5 Bridge
    mt5_login: str = ""
    mt5_password: str = ""
    mt5_server: str = "XMGlobal-MT5 2"
    mt5_path: str = ""

    # HARD SAFETY LOCK: real broker order routing (CCXT / MT5) stays OFF unless explicitly enabled
    # via env `ALLOW_LIVE_BROKER_ORDERS=true`. While False every live adapter call hard-refuses and
    # all BROKER_API flows are tracked in Paper/Sim mode (14-day untouched forward test safety).
    allow_live_broker_orders: bool = False

    # OBSERVATION MODE (default OFF since 2026-12-01 at the owner's request: BUY/SELL alerts go to the phone).
    # The fee-aware 6-month backtests (v11.5 and v12 NFI, 10 pairs) showed no proven edge; env
    # `SIGNALS_OBSERVATION_MODE=true` mutes every automatic WhatsApp / Android / lifecycle notification again.
    signals_observation_mode: bool = False
    # NFI signal types no longer emitted (comma-separated tag names). The dip-reclaim BUY lost money in every
    # window measured (9 crypto pairs, 15m/30m/1h, 2025 and 2026, after costs). Empty = emit every type.
    nfi_retired_tags: str = "NFI_L1_DIP_RECLAIM"

    # Canonical default simulation / paper starting balance ($100.00 across Pro, /ozel & Sim books)
    default_sim_balance_usd: float = 100.0

    # Optional Turkish WhatsApp trade-lifecycle pushes (TP1 partial / BE / trailing). Off by default
    # so tests & local runs never hit the bridge; enable with `WHATSAPP_LIFECYCLE_ALERTS=true`.
    whatsapp_lifecycle_alerts: bool = False


settings = Settings()
