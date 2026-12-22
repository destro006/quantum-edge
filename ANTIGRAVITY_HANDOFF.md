# Quantum Edge — NOVA_CORTEX_V5 Antigravity Handoff Guide

## 1. Repository & Production Targets
- **GitHub Repository**: `https://github.com/destro006/quantum-edge.git`
- **Branch**: `main` (base commit `e80d505` / `NOVA_CORTEX_V4`; working tree in this archive contains the full `NOVA_CORTEX_V5` upgrade: 31 modified files + 7 new files)
- **Live Production URL (Railway)**: `https://quantum-edge-terminal-production.up.railway.app`
- **Healthcheck Endpoint**: `https://quantum-edge-terminal-production.up.railway.app/api/health`
- **Android APK Download URL**: `https://quantum-edge-terminal-production.up.railway.app/api/mobile/QuantumEdge-Android-Universal.apk`
- **Deploy Config (`railway.json`)**:
  - Builder: `DOCKERFILE` (`Dockerfile`)
  - Healthcheck: `/api/health` (timeout `180s`)
  - Restart policy: `ON_FAILURE` (max retries `10`)
  - Replicas: `1`
- **Railway Deploy Command (from `AGENTS.md`)**:
  ```bash
  railway up --ci --service quantum-edge-terminal --environment production
  ```

## 2. What Is Included in This Archive
- Full `quantum-edge` source tree (`backend/`, `frontend/`, `tools/`, `mobile-android/`, `whatsapp-bridge/`, `Dockerfile`, `railway.json`, `AGENTS.md`, configs, `.env.example` templates).
- **Excluded for Drive upload size & secret hygiene**:
  - `.git/` (20.2 MB pack history — clone from GitHub to link git history)
  - `backend/static/QuantumEdge-Android-Universal.apk` (3.1 MB — served live from Railway)
  - `frontend/node_modules`, `frontend/.next`, `frontend/out`
  - `__pycache__`, `.pytest_cache`, `.venv`, `*.pyc`, `*.log`
  - `*.db`, `*.db-wal`, `*.db-shm`
  - `.env` (real secrets are excluded; `.env.example` files are preserved)
  - `*.zip`

## 3. Verified NOVA_CORTEX_V5 Upgrades
- **Instant Timeframe Switching**: `0 ms` client-side cache + `0.80–3.00 ms` warm backend closed-bar cache + `GET /api/nova/signals/bundle` pre-warm.
- **Timeframe-Matched Accuracy Badges**: Strict per-timeframe pills for `1dk`, `5dk`, `10dk`, `15dk`, `30dk`, `1sa`, `4sa`, `1gün`.
- **Higher Blind Walk-Forward Accuracy (`lookahead = 0`, Last 30% Holdout)** without reducing total signal count (`2,287 -> 2,549`, `+11.5%`).
- **Quality Gates Already Passed Locally**:
  - `pytest -q tests/test_nova_hardening_and_learning.py tests/test_nova_engine.py` -> `49 passed, 0 failed`
  - `npx tsc --noEmit && npm run build` (in `frontend/`) -> `0 errors`

## 4. Antigravity Migration & Railway Deployment Checklist
1. Clone `https://github.com/destro006/quantum-edge.git` (or open existing clone) and extract this archive over it so git history stays linked to `origin/main`.
2. Run quality checks before pushing:
   ```bash
   cd backend && pytest -q tests/test_nova_hardening_and_learning.py tests/test_nova_engine.py
   cd ../frontend && npm install && npx tsc --noEmit && npm run build
   ```
3. Verify no `.env` secrets, `*.db*`, or `*.zip` files are staged:
   ```bash
   git status -s
   ```
4. Commit and push to `origin/main`:
   ```bash
   git add -A
   git commit -m "feat(nova-v5): instant timeframe switching, independent 1m/5m/10m/15m engines, and accurate TF badges"
   git push origin main
   ```
5. Deploy to Railway production:
   ```bash
   railway up --ci --service quantum-edge-terminal --environment production
   ```
6. Post-deploy verification:
   - Check `https://quantum-edge-terminal-production.up.railway.app/api/health` returns healthy `200 OK`.
   - Open the UI and confirm `1dk / 5dk / 10dk / 15dk / 30dk / 1sa / 4sa / 1gün` switch instantly with accurate per-timeframe pills.
