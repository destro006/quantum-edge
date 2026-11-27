# QUANTUM EDGE — PERMANENT WORKFLOW RULE: SEQUENTIAL GATED AUTO-DEPLOY

1. **SINGLE-AGENT SEQUENTIAL EXECUTION:**
   - Work sequentially in a single main agent for multi-file engineering releases to prevent parallel subagent merge conflicts or stalled tasks.
   - Always inspect `git status` and `git diff` first and reuse clean existing changes on disk.

2. **LOCAL VERIFICATION GATES (MANDATORY BEFORE ANY COMMIT / PUSH):**
   - Complete all code changes, idempotent database migrations, and Walk-Forward suites locally.
   - Run full quality gates and require **100% PASS (`0` errors)** before staging or pushing:
     - `pytest -q tests` (`backend/`)
     - `npx tsc --noEmit` (`frontend/`)
     - `npm run build` (`frontend/`)
   - Verify `.gitignore` and secret hygiene before commit: ensure `.env*` (except `.env.example`), `*.zip`, `*_KOD.txt`, `*_BEYIN.txt`, `brain_snapshot*.json`, `brain_backup_*.json`, and `*.db*` are excluded and never tracked or pushed.

3. **AUTOMATIC SEQUENTIAL PUSH, DEPLOY & LIVE E2E VERIFICATION:**
   - Once all local gates pass cleanly with `0` errors, **automatically** commit on `main`, push to GitHub (`origin/main`), deploy to Railway production (`railway up --ci --service quantum-edge-terminal --environment production`), and execute live HTTP + WebSocket (`/ws/stream`) + Playwright E2E verification without waiting for manual confirmation.
