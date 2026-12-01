#!/bin/bash
# Demo: State-of-the-art video detector (D3). Opens http://127.0.0.1:7864 in the browser.
set -e
cd "$(dirname "$0")/.."
[ -d .venv ] || bash scripts/setup.sh
source .venv/bin/activate
[ -d external/D3 ] || bash scripts/setup_sota_video.sh
python app.py --show sota-video --port 7864 "$@"
