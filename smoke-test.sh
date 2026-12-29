#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Minimal API smoke test for NemoChonk-Nano-95B-A7B-Derisked on oMLX
set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8131}"
MODEL="${MODEL:-nemochonk-nano-95b-derisked}"

echo "Checking models endpoint: ${BASE_URL}/v1/models"
curl -fsS "${BASE_URL}/v1/models" | head -c 400
echo ""

echo "Running completion check..."
curl -fsS "${BASE_URL}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{
    \"model\": \"${MODEL}\",
    \"messages\": [{\"role\": \"user\", \"content\": \"Reply with the single word OK.\"}],
    \"temperature\": 0.0,
    \"max_tokens\": 1024,
    \"reasoning_effort\": \"low\"
  }"
echo ""
