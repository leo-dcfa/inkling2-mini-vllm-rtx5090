#!/usr/bin/env bash
# Smoke-test the running server (tools/check.py): key, listed, reasoning, tool calls (also streamed), image, speed.
#   ./check.sh            the base model
#   ./check.sh --adapter  the pi adapter (served when the server was started with --adapter)
source "$(dirname "$0")/common.sh"
model=$SERVED_NAME
case ${1:-} in
  --adapter) model=$ADAPTER_NAME ;;
  '') ;;
  *) die "usage: ./check.sh [--adapter]" ;;
esac
API_KEY=$(api_key) exec python3 -I tools/check.py "$URL" "$model"
