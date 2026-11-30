#!/usr/bin/env bash
# Smoke-test the running server (tools/check.py): key, listed, reasoning, tool calls (also streamed), image, speed.
source "$(dirname "$0")/common.sh"
API_KEY=$(api_key) exec python3 -I tools/check.py "$URL" "$SERVED_NAME"
