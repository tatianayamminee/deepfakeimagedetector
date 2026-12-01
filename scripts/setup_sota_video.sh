#!/bin/bash
# State-of-the-art VIDEO detector from GitHub: D3 (Zheng et al., ICCV 2025), a training-free detector.
#   1. downloads its code from GitHub into external/
#   2. installs the three extra libraries it needs
#   3. downloads the pretrained video encoder it uses (X-CLIP, 780 MB, from Hugging Face)
#   4. runs it next to our video model on the example clips
# Run the full test on the unseen test videos afterwards with:  python compare_existing.py --video --test
set -e
cd "$(dirname "$0")/.."
[ -d .venv ] || bash scripts/setup.sh
source .venv/bin/activate
command -v ffmpeg >/dev/null 2>&1 || { echo "D3 needs ffmpeg. Install it first (Mac: brew install ffmpeg)."; exit 1; }
mkdir -p external
[ -d external/D3 ] || git clone --depth 1 https://github.com/Zig-HS/D3 external/D3
# transformers is pinned to the version D3 itself uses: newer versions do not load the X-CLIP weights correctly
if python -m pip --version >/dev/null 2>&1; then python -m pip install -q "transformers==4.57.0" timm albumentations
else uv pip install -q --python "$(command -v python)" "transformers==4.57.0" timm albumentations; fi
HF_HUB_DISABLE_XET=1 python - <<'PY'
from huggingface_hub import hf_hub_download
for name in ("config.json", "model.safetensors"):  # resumes if the connection drops
    print("downloaded", hf_hub_download("microsoft/xclip-base-patch16", name))
PY
python compare_existing.py --video
