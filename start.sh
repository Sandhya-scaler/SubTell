#!/usr/bin/env bash
# Starts the SubTell engine and the desktop HUD together. Ctrl+C stops both.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
ROOT="$PWD"
PYTHON="$ROOT/engine/venv/bin/python"

fail() { echo "❌ $1" >&2; exit 1; }

# --- Check the setup first, so problems show up as one clear message
[ -x "$PYTHON" ] || fail "Python environment missing. Run: cd engine && python3.14 -m venv venv && venv/bin/pip install -r requirements.txt"
[ -f engine/.env ] || fail "engine/.env missing. Run: cp engine/.env.example engine/.env  (then add your Groq key)"
[ -x desktop/node_modules/.bin/concurrently ] || fail "Desktop packages missing. Run: cd desktop && npm install"
if command -v lsof >/dev/null 2>&1; then
  for port in 8000 5173; do
    if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
      fail "Port $port is already in use. Is SubTell already running?"
    fi
  done
fi

# Job control gives each app its own process group, so we can stop it with all its children.
set -m
ENGINE_PID=""
DESKTOP_PID=""

alive() { [ -n "$1" ] && kill -0 -- "-$1" 2>/dev/null; }

cleanup() {
  trap - EXIT
  trap '' INT TERM HUP
  echo
  echo "🛑 Stopping SubTell..."
  alive "$DESKTOP_PID" && kill -TERM -- "-$DESKTOP_PID" 2>/dev/null
  alive "$ENGINE_PID" && kill -INT -- "-$ENGINE_PID" 2>/dev/null
  for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16; do
    alive "$DESKTOP_PID" || alive "$ENGINE_PID" || break
    sleep 0.5
  done
  # Anything still running after 8 seconds is stuck
  alive "$DESKTOP_PID" && kill -KILL -- "-$DESKTOP_PID" 2>/dev/null
  alive "$ENGINE_PID" && kill -KILL -- "-$ENGINE_PID" 2>/dev/null
  wait 2>/dev/null
  echo "✅ Engine and HUD stopped."
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP

echo "🚀 Starting SubTell (press Ctrl+C to stop)"
(cd engine && exec "$PYTHON" server.py) </dev/null &
ENGINE_PID=$!
(cd desktop && exec npm start) </dev/null &
DESKTOP_PID=$!
# Off again, otherwise Ctrl+C would only reach the "sleep" below and never this script.
set +m

# If either one stops on its own, stop the other too
while true; do
  if ! kill -0 "$ENGINE_PID" 2>/dev/null; then echo "⚠️ The engine stopped. See the messages above."; exit 1; fi
  if ! kill -0 "$DESKTOP_PID" 2>/dev/null; then echo "⚠️ The HUD stopped."; exit 1; fi
  sleep 1
done
