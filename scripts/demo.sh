#!/usr/bin/env bash
# Walks through the assignment's example scenario against a running server.
# Usage: ./scripts/demo.sh [base_url]
set -euo pipefail
BASE="${1:-http://localhost:8000}"
USER_ID="demo-$(date +%s)"

post() {
  echo "▶ [$1] $2"
  curl -s "$BASE/chat" -H 'Content-Type: application/json' \
    -d "$(python3 -c 'import json,sys; print(json.dumps({"user_id": sys.argv[1], "session_id": sys.argv[2], "message": sys.argv[3]}))' "$USER_ID" "$1" "$2")" \
    | python3 -m json.tool --no-ensure-ascii
  echo
}

post session-1 "I'm planning to switch jobs next year, and I prefer advice in Hindi."
post session-1 "I also love painting on weekends."
post session-1 "What should I focus on for my career?"
post session-1 "Why do you say that?"
post session-2 "What do you remember about my career plans?"

echo "▶ Stored memories for $USER_ID"
curl -s "$BASE/users/$USER_ID/memories" | python3 -m json.tool --no-ensure-ascii
