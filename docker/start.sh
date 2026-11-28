#!/usr/bin/env bash
set -euo pipefail

export PORT="${PORT:-8080}"
envsubst '${PORT}' < /app/docker/nginx.conf.template > /etc/nginx/nginx.conf

mkdir -p /app/backend/data

SHUTTING_DOWN=0
BACKEND_WATCHDOG_PID=""
FRONTEND_WATCHDOG_PID=""
WA_WATCHDOG_PID=""
NGINX_PID=""

cleanup() {
  if [ "${SHUTTING_DOWN}" -eq 1 ]; then
    return
  fi
  SHUTTING_DOWN=1
  echo "[QUANTUM EDGE] Graceful shutdown signal received; stopping Nginx & workers..." >&2
  if [ -n "${NGINX_PID}" ] && kill -0 "${NGINX_PID}" 2>/dev/null; then
    nginx -s quit 2>/dev/null || kill -TERM "${NGINX_PID}" 2>/dev/null || true
  fi
  for pid in "${BACKEND_WATCHDOG_PID}" "${FRONTEND_WATCHDOG_PID}" "${WA_WATCHDOG_PID}"; do
    if [ -n "${pid}" ] && kill -0 "${pid}" 2>/dev/null; then
      kill -TERM "${pid}" 2>/dev/null || true
    fi
  done
  pkill -TERM -f "uvicorn app.main:app" 2>/dev/null || true
  pkill -TERM -f "next-server" 2>/dev/null || true
  wait 2>/dev/null || true
  exit 0
}

trap cleanup SIGTERM SIGINT

# 1. Auto-healing WhatsApp Baileys Bridge Supervisor
(
  while [ "${SHUTTING_DOWN}" -eq 0 ]; do
    node /app/whatsapp-bridge/src/index.js || true
    sleep 2
  done
) &
WA_WATCHDOG_PID=$!

# 2. Auto-healing Python FastAPI Quantitative Backend Watchdog (`127.0.0.1:8000`)
(
  while [ "${SHUTTING_DOWN}" -eq 0 ]; do
    /opt/venv/bin/uvicorn app.main:app \
      --host 127.0.0.1 \
      --port 8000 \
      --app-dir /app/backend \
      --timeout-keep-alive 30 \
      --timeout-graceful-shutdown 10 && rc=0 || rc=$?
    echo "[WATCHDOG] Backend exited (${rc}), restarting in 1s..." >&2
    sleep 1
  done
) &
BACKEND_WATCHDOG_PID=$!

# 3. Auto-healing Next.js Frontend Watchdog (`127.0.0.1:3000`)
(
  cd /app/frontend
  while [ "${SHUTTING_DOWN}" -eq 0 ]; do
    ./node_modules/.bin/next start -H 127.0.0.1 -p 3000 && rc=0 || rc=$?
    echo "[WATCHDOG] Next.js exited (${rc}), restarting in 1s..." >&2
    sleep 1
  done
) &
FRONTEND_WATCHDOG_PID=$!

# 4. Zero-502 Strict Upstream Readiness Gate (poll every 0.25s up to 35s BEFORE opening Nginx on $PORT)
READY=0
for _ in $(seq 1 140); do
  if curl -fsS --max-time 2 http://127.0.0.1:8000/api/health >/dev/null 2>&1 && \
     curl -fsS --max-time 2 http://127.0.0.1:3000 >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 0.25
done

if [ "${READY}" -ne 1 ]; then
  echo "[FATAL] Backend (:8000/api/health) or Frontend (:3000) failed readiness gate within 35s! Aborting before Nginx starts so Railway keeps previous healthy deployment live." >&2
  cleanup
  exit 1
fi

echo "[QUANTUM EDGE] Backend (:8000) & Frontend (:3000) verified 200 OK — opening Nginx on port ${PORT}."

nginx -g 'daemon off;' &
NGINX_PID=$!

wait "${NGINX_PID}"
