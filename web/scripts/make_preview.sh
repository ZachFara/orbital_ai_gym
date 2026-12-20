#!/bin/sh
# Renders web/public/preview.png (1200x630, the link-preview card) from a real frame of the app.
# Needs Google Chrome and a dev server is started and stopped here. Usage: web/scripts/make_preview.sh
set -e
cd "$(dirname "$0")/.."
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
PORT=5973
npx vite --port $PORT --host 127.0.0.1 >/dev/null 2>&1 &
PID=$!
trap 'kill $PID' EXIT
sleep 3
mkdir -p public
"$CHROME" --headless=new --disable-gpu --hide-scrollbars --window-size=1200,630 --virtual-time-budget=15000 \
  --screenshot="$PWD/public/preview.png" "http://127.0.0.1:$PORT/?preview"
ls -l public/preview.png
