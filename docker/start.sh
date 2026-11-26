#!/usr/bin/env bash
set -euo pipefail

export PORT="${PORT:-8080}"
envsubst '${PORT}' < /app/docker/nginx.conf.template > /etc/nginx/nginx.conf

mkdir -p /app/backend/data

# 1. Start WhatsApp Baileys Bridge
node /app/whatsapp-bridge/src/index.js &

# 2. Start Python FastAPI Quantitative Backend
/opt/venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 --app-dir /app/backend &

# 3. Start Next.js Frontend
(cd /app/frontend && ./node_modules/.bin/next start -H 127.0.0.1 -p 3000) &

# Wait for backend & frontend to become ready before opening Nginx
for _ in $(seq 1 45); do
  if curl -fsS http://127.0.0.1:8000/api/health >/dev/null 2>&1 && curl -fsS http://127.0.0.1:3000 >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

exec nginx -g 'daemon off;'
