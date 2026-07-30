# Live Eval Bench — web SPA (static build served by nginx on Cloud Run).
#
# STATUS: layout verified (npm ci succeeds against the checked-in
# package-lock.json), but a full image build is blocked on the SPA source,
# which is still being authored in parallel (`npm run build` currently fails
# on missing src/screens/* modules + tsc errors). Re-run
# `docker build -t gemini-live-eval-web web/` once web/src compiles.
#
# Build from the web/ DIRECTORY:  docker build -t gemini-live-eval-web web/
# syntax=docker/dockerfile:1

FROM node:22-bookworm-slim AS builder
WORKDIR /app
COPY package.json package-lock.json* ./
RUN npm ci
COPY . .
RUN npm run build

FROM nginx:1.27-alpine-slim AS runtime
# Template the Cloud Run $PORT into the listen directive at startup.
COPY nginx.conf /etc/nginx/templates/default.conf.template
COPY --from=builder /app/dist /usr/share/nginx/html
# Non-root: the official image supports it once nginx-writable dirs are owned.
RUN rm /etc/nginx/conf.d/default.conf 2>/dev/null || true \
    && chown -R nginx:nginx /var/cache/nginx /etc/nginx/conf.d \
    && touch /run/nginx.pid && chown nginx:nginx /run/nginx.pid
USER nginx
ENV PORT=8080
EXPOSE 8080
# The stock entrypoint runs envsubst over /etc/nginx/templates/*.template.
CMD ["nginx", "-g", "daemon off;"]
