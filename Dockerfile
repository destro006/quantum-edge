FROM node:20-bookworm-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATABASE_PATH=/app/backend/data/quantum_edge.db \
    WHATSAPP_BRIDGE_URL=http://127.0.0.1:3001

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    nginx \
    gettext-base \
    curl \
    ca-certificates \
    tzdata \
    procps \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Python quantitative backend venv
COPY backend/requirements.txt /app/backend/requirements.txt
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir -r /app/backend/requirements.txt

# WhatsApp Baileys bridge
# (lockfiles copied + `npm ci` => byte-identical, reproducible dependency trees on every Railway build)
COPY whatsapp-bridge/package.json whatsapp-bridge/package-lock.json /app/whatsapp-bridge/
RUN cd /app/whatsapp-bridge && npm ci --omit=dev --no-audit --no-fund

# Next.js frontend build
COPY frontend/package.json frontend/package-lock.json /app/frontend/
RUN cd /app/frontend && npm ci --no-audit --no-fund
COPY frontend /app/frontend
RUN cd /app/frontend && npm run build

# Copy backend, whatsapp-bridge source, and nginx/startup scripts
COPY backend /app/backend
COPY whatsapp-bridge /app/whatsapp-bridge
COPY docker /app/docker

RUN sed -i 's/\r$//' /app/docker/start.sh && chmod +x /app/docker/start.sh \
    && find /app/backend -name '__pycache__' -type d -prune -exec rm -rf {} + \
    && rm -f /app/backend/quantum_brain.db*

EXPOSE 8080

CMD ["/app/docker/start.sh"]
