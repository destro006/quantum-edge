FROM node:20-bookworm-slim

ENV NODE_ENV=production \
    WHATSAPP_BRIDGE_PORT=3001

WORKDIR /app

COPY whatsapp-bridge/package.json /app/package.json
RUN npm install --omit=dev

COPY whatsapp-bridge/src /app/src
RUN mkdir -p /app/auth_info

EXPOSE 3001

CMD ["node", "src/index.js"]
