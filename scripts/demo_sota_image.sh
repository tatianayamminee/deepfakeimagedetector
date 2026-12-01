#!/bin/bash
# Demo: State-of-the-art image detector (NPR). Opens http://127.0.0.1:7863 in the browser.
set -e
cd "$(dirname "$0")/.."
[ -d .venv ] || bash scripts/setup.sh
source .venv/bin/activate
[ -d external/NPR-DeepfakeDetection ] || bash scripts/setup_sota_image.sh
python app.py --show sota-image --port 7863 "$@"
