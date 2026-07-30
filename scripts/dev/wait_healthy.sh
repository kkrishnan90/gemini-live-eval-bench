#!/usr/bin/env bash
# Poll docker compose services until all are healthy (or running, if no
# healthcheck is defined). Times out after TIMEOUT seconds (default 60).
set -euo pipefail

TIMEOUT="${TIMEOUT:-60}"
INTERVAL=2

if docker compose version >/dev/null 2>&1; then
  COMPOSE=(docker compose)
elif command -v docker-compose >/dev/null 2>&1; then
  COMPOSE=(docker-compose)
else
  echo "error: neither 'docker compose' nor 'docker-compose' found" >&2
  exit 1
fi

deadline=$((SECONDS + TIMEOUT))

while true; do
  unhealthy=()
  services=$("${COMPOSE[@]}" ps --services 2>/dev/null || true)
  if [[ -z "$services" ]]; then
    unhealthy+=("<no services up yet>")
  else
    while IFS= read -r svc; do
      cid=$("${COMPOSE[@]}" ps -q "$svc" 2>/dev/null || true)
      if [[ -z "$cid" ]]; then
        unhealthy+=("$svc (not created)")
        continue
      fi
      status=$(docker inspect -f '{{.State.Status}}' "$cid")
      health=$(docker inspect -f '{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}' "$cid")
      if [[ "$health" == "healthy" ]]; then
        continue
      elif [[ "$health" == "none" && "$status" == "running" ]]; then
        continue
      else
        unhealthy+=("$svc ($status/$health)")
      fi
    done <<< "$services"
  fi

  if [[ ${#unhealthy[@]} -eq 0 ]]; then
    echo "All compose services healthy."
    exit 0
  fi

  if (( SECONDS >= deadline )); then
    echo "error: timed out after ${TIMEOUT}s waiting for: ${unhealthy[*]}" >&2
    "${COMPOSE[@]}" ps >&2 || true
    exit 1
  fi

  echo "waiting for: ${unhealthy[*]}"
  sleep "$INTERVAL"
done
