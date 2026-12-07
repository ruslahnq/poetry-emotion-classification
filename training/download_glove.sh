#!/usr/bin/env bash
# Download glove.6B.300d.txt into the repo root (skipped if it is already there).
set -euo pipefail
cd "$(dirname "$0")/.."   # repo root

if [ ! -f glove.6B.300d.txt ]; then
    # Hugging Face mirror of the Stanford file (nlp.stanford.edu is sometimes blocked)
    wget -nc https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip
    unzip -o glove.6B.zip glove.6B.300d.txt
    rm glove.6B.zip
fi
