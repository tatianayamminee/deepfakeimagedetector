#!/bin/bash
# Demo: OUR application, one website that checks images and videos. Opens http://127.0.0.1:7861 in the browser.
set -e
cd "$(dirname "$0")/.."
[ -d .venv ] || bash scripts/setup.sh
source .venv/bin/activate
python app.py --show ours --port 7861 "$@"
