#!/usr/bin/env bash
# Grid search for both models (tune.py). Writes training/hparams/baseline.json and bilstm.json.
# Run from anywhere:  bash training/run_tuning.sh     Logs: logs/tune_<model>.log
set -euo pipefail
cd "$(dirname "$0")/.."   # repo root
mkdir -p logs

bash training/download_glove.sh
python training/tune.py --model baseline 2>&1 | tee logs/tune_baseline.log
python training/tune.py --model bilstm   2>&1 | tee logs/tune_bilstm.log
