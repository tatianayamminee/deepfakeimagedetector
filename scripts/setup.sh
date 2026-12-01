#!/bin/bash
# Create the Python environment of the project. Needed once per computer (Python 3.10 or newer).
set -e
cd "$(dirname "$0")/.."
if [ -d .venv ]; then echo "Environment already exists (.venv)."; exit 0; fi
if command -v uv >/dev/null 2>&1; then
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
else
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
fi
echo "Environment ready."
