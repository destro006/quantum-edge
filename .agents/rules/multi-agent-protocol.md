# Quantum Edge Multi-Agent Verification Protocol (Mandatory)

Every non-trivial backend, quant, SQLite, API, or frontend task in this repository MUST execute the **4-Agent Pipeline** in strict order without skipping stages:

1. **Stage 1 — `preflight-conflict-auditor` (Read-Only, `.agents/agents/preflight-conflict-auditor.md`)**
   - Runs **BEFORE** editing any code.
   - Maps touched endpoints, SQLite tables (`qe_nova_signals.db`, `quantum_brain.db`, `/tmp/qe_candles.db`), caches, and UI consumers.
   - Returns a **Pre-Flight Conflict & Invariant Report** covering endpoint parity, `POOL_80` + alias resolution, WAL lock safety, zero-lookahead, domain isolation / winner immunity, and IP redaction.

2. **Stage 2 — Coordinator Implementation**
   - Implements complete, end-to-end working code (zero placeholders, zero `TODO` stubs).
   - Tracks multi-step execution in `PROGRESS.md` at repo root.
   - Adds targeted regression tests under `backend/tests/`.

3. **Stage 3 — `quant-and-backend-challenger` (Read-Only, `.agents/agents/quant-and-backend-challenger.md`)**
   - Audits `git diff` and new files **BEFORE** committing.
   - Blocks commit (`VERDICT: BLOCK`) on any legacy `slot_fp` leak, cold timeout / blocking I/O, GIL starvation, `LOCKED_CELLS` vs `v112_core_override` re-lock oscillation, `None.toFixed()` risk, test-mock break, parity mismatch, or IP leak.
   - Commit proceeds ONLY after **`VERDICT: APPROVE`** (all blockers resolved).

4. **Stage 4 — `live-production-verifier` (`.agents/agents/live-production-verifier.md`)**
   - Runs full pre-push gates:
     - Backend NOVA/V10–V13/Gold/Auth/Redaction/Leaderboard pytest suites (`0` failures).
     - Frontend `npx tsc --noEmit` + `npm run build` (`0` errors).
   - After `git push origin main`, runs:
     ```bash
     python backend/scripts/verify_live_production.py \
       --base-url https://quantum-edge-terminal-production.up.railway.app \
       --expected-sha <NEW_SHA> \
       --wait-deploy-sec 420 \
       --max-cold-sec 4.5
     ```
   - Must exit **`0`**. Any live failure triggers an immediate surgical hotfix, re-test, push, and re-verification cycle.

## Standing Non-Negotiable Invariants
- **Strict Zero-Lookahead (`lookahead == 0`):** Causal closed bars `<= i`, train-only scoring (`bar_ts < train_end_ts` and `resolved_ts <= train_end_ts`), embargo purge, untouched 30% blind holdout, realistic spread/fees/slippage, stop-first intrabar tie-breaking.
- **Gold vs Crypto/FX/Indices Domain Isolation:** `XAUUSD` (`GoldProEngine` / `GoldCellTrainer` / `GOLD_BANNED_FLAGS`, `rvol_min == 0.0`) never shares weights, `rvol` gates, or exit chokes with non-Gold symbols.
- **Healthy Winner Immunity:** `XAUUSD|5m`, `XAUUSD|10m`, and any verified healthy winner (`n >= 12, WR >= 62%, PF >= 1.15` without live-forward breakdown) remain untouched. Active `v112_core_override` rows on unlocked cells never silently re-lock across reboots.
- **Full 80-Pair + Alias Resolution:** All `/api/nova/*`, `/api/market/*`, and `/api/apex/*` endpoints resolve `INSTRUMENTS`, `POOL_80_INSTRUMENTS`, and `SYMBOL_ALIASES` (`GER40 -> DE40`, etc.) via `resolve_any_80_instrument` and return `HTTP 404` (never `500 KeyError`) on unknown symbols.
- **Strict Server-Side IP Redaction & Turkish UI:** Non-admin (`guest` / `user`) responses pass through `backend/app/auth/redaction.py` with `0` leaked indicator names, specialist codes, raw parameters, weights, or internal engine identifiers. All user-facing copy is natural **Turkish**.
- **Chart / Watchlist / Report Parity:** `/api/nova/signals`, `/api/nova/leaderboard`, and `/api/nova/daily-brain-report` agree strictly on `slot_fp`, `shield_active`, `accuracy_pct`, and `display_badge_tr`. Shielded cells with `< min_disp_n` or `< 58.0%` post-quarantine never leak old percentages; ungraduated `< 55.0%` cells are quarantined immediately under `full_window_quarantine`.
