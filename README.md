# QUANTUM EDGE — AI-Powered Multi-Asset Trading, Signal & Auto-Execution Terminal

Institutional-grade multi-asset trading workstation combining pair-specific quantitative strategy engines, live AI news/macro sentiment intelligence, instant multi-recipient WhatsApp alerting, and guarded automated execution (Paper, CCXT Crypto, and XM MetaTrader 5).

## Architecture

- `/frontend` — Next.js 14 (App Router) + TypeScript + Tailwind CSS + Zustand + TradingView Lightweight Charts (custom canvas Order Block & FVG primitives, 60fps tick updates).
- `/backend` — Python 3.11+ FastAPI + asyncio + WebSockets + vectorized NumPy/Pandas/SciPy quant engines + SQLite persistence + in-memory ring buffers.
- `/whatsapp-bridge` — Node.js + `@whiskeysockets/baileys` (100% free QR-code pairing from the UI) + optional Meta WhatsApp Cloud API adapter.

## Out-of-the-Box Zero-Key Mode

Every component runs immediately with zero paid keys or Docker:
- **Market Data**: Live Binance public klines/funding (when online) + high-fidelity Microstructure OHLCV & Tick engine fallback across Crypto (`BTC/USDT`, `ETH/USDT`, `SOL/USDT`, `BNB/USDT`), Gold/Commodities (`XAUUSD`, `XAGUSD`), and Forex Majors (`EURUSD`, `GBPUSD`, `USDJPY`, `GBPJPY`).
- **AI Sentiment**: Groq (`llama-3.3-70b-versatile`) -> Gemini (`gemini-2.5-flash`) -> deterministic FinLexicon local scorer (<5ms).
- **WhatsApp**: Live Baileys QR pairing or instant Demo Preview delivery log.
- **Execution**: Guarded Paper Broker ($100k starting equity) + optional CCXT & XM MT5 adapters.

## Quick Start (Windows PowerShell)

```powershell
.\start-all.ps1
```

Services:
- Frontend Terminal: `http://localhost:3000`
- FastAPI Backend & WebSocket: `http://127.0.0.1:8000`
- WhatsApp Baileys Bridge: `http://127.0.0.1:3001`
