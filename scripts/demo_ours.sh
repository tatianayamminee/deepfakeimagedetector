#!/bin/bash
# Demo: OUR application, one website that checks images and videos. Opens http://127.0.0.1:7861 in the browser.
# Add --share to also get a public link with a QR code, so that people can open the demo on their phones.
# A demo that is already running is left alone, because a restart changes the public link: this script then only
# opens its page. To restart it on purpose:  bash scripts/demo_ours.sh --restart [--share]
set -e
cd "$(dirname "$0")/.."
[ -d .venv ] || bash scripts/setup.sh
source .venv/bin/activate
RUNNING=$(lsof -ti tcp:7861 -sTCP:LISTEN 2>/dev/null || true)
if [ "$1" = "--restart" ]; then
  shift
  if [ -n "$RUNNING" ]; then kill $RUNNING; sleep 1; fi
elif [ -n "$RUNNING" ]; then
  echo "The demo is already running: http://127.0.0.1:7861"
  echo "(To restart it, which changes the public link:  bash scripts/demo_ours.sh --restart --share)"
  python -m webbrowser http://127.0.0.1:7861 >/dev/null
  exit 0
fi
# On a Mac, caffeinate keeps the computer awake while the demo runs (a sleeping computer pauses the public link).
AWAKE=""
command -v caffeinate >/dev/null 2>&1 && AWAKE="caffeinate -i"
$AWAKE python app.py --show ours --port 7861 "$@"
