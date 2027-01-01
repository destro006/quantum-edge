# AGENTS.md — Quantum Edge Repository Engineering & Multi-Agent Governance

This repository enforces a permanent **4-Agent Self-Auditing Pipeline** defined in `.agents/rules/multi-agent-protocol.md` and `.agents/agents/`:

| Stage | Agent | Mode | Gate |
| :--- | :--- | :--- | :--- |
| 1 | `.agents/agents/preflight-conflict-auditor.md` | Read-Only | Pre-edit Conflict & Invariant Report |
| 2 | Coordinator (Implementer) | Read/Write | Complete implementation + targeted pytest |
| 3 | `.agents/agents/quant-and-backend-challenger.md` | Read-Only | Adversarial `git diff` review (`APPROVE` / `BLOCK`) |
| 4 | `.agents/agents/live-production-verifier.md` | Verify/QA | `pytest`, `tsc`, `npm run build`, and live Railway certification |

## Required Live Production Verification Script
```bash
backend/.venv/Scripts/python.exe backend/scripts/verify_live_production.py \
  --base-url https://quantum-edge-terminal-production.up.railway.app \
  --expected-sha <COMMIT_SHA> \
  --wait-deploy-sec 420 \
  --max-cold-sec 4.5
```

## Non-Negotiable Invariants
1. **Zero Lookahead (`lookahead == 0`)** — strictly causal bars, train/embargo/holdout separation, realistic costs, stop-first tie-breaking.
2. **Gold Domain Isolation & Winner Immunity** — `XAUUSD` never shares weights/gates with Crypto/FX/Indices; `XAUUSD|5m`, `XAUUSD|10m`, and `n >= 12, WR >= 62%, PF >= 1.15` healthy winners remain untouched.
3. **80-Pair + Alias Resolution** — every symbol endpoint uses `resolve_any_80_instrument(...)` (`GER40 -> DE40`, etc.) and returns `404` on unknown symbols (never `500 KeyError`).
4. **Cold/Warm Latency** — warm endpoints `< 1.5s`, cold `/api/nova/signals` `< 4.5s` via causal HTF resampling and cooperative single-vCPU foreground yielding; zero SQLite writes inside `GET`.
5. **100% Parity & Anti-Ghost Hygiene** — `slot_fp` enforced on both `is_live_forward == 1` and `is_live_forward == 0` for overrides/shields; no `0.0%` ghost rows, no `< 58%` shielded leaks, no ungraduated `< 55%` legacy cells emitting unfiltered signals.
6. **100% Server-Side IP Redaction & Turkish UX** — `0` leaked indicator/specialist/formula/engine tokens on non-admin HTTP/WS payloads; natural Turkish user-facing copy.
