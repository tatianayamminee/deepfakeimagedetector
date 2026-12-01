#!/bin/bash
# State-of-the-art IMAGE detector from GitHub: NPR (Tan et al., CVPR 2024).
#   1. downloads its code and trained weights from GitHub (48 MB) into external/
#   2. runs it next to our model on the 12 example images
# Run the full 2,000-image test afterwards with:  python compare_existing.py --test
set -e
cd "$(dirname "$0")/.."
[ -d .venv ] || bash scripts/setup.sh
source .venv/bin/activate
mkdir -p external
[ -d external/NPR-DeepfakeDetection ] || git clone --depth 1 https://github.com/chuangchuangtan/NPR-DeepfakeDetection external/NPR-DeepfakeDetection
python compare_existing.py
