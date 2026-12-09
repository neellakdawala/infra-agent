#!/usr/bin/env bash
# Fresh scenario environment. Run before EVERY experiment; never test against stale containers.
set -euo pipefail
APPS="$(cd "$(dirname "$0")" && pwd)/apps"   # absolute path, works from any directory

docker rm -f payments worker api web billing >/dev/null 2>&1 || true

docker run -d --name payments --restart on-failure:5 -v "$APPS:/app:ro" alpine:3.20 sh /app/payments.sh
docker run -d --name worker -m 32m --memory-swap 32m -v "$APPS:/app:ro" python:3.12-alpine python /app/worker.py
docker run -d --name api -e PORT=abc -e DB_PASSWORD=s3cret -v "$APPS:/app:ro" python:3.12-alpine python /app/api.py
docker run -d --name billing -v "$APPS:/app:ro" alpine:3.20 sh /app/billing.sh
docker run -d --name web --restart unless-stopped -p 8080:80 nginx:alpine

sleep 8
docker ps -a --format 'table {{.Names}}\t{{.Status}}'