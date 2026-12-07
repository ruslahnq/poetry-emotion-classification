#!/usr/bin/env bash
# Every run in the report (Table 3), 3 seeds each, then the evaluation.
# Uses the tuned values in training/hparams/ (the BiLSTM ablations reuse bilstm.json).
# Run from anywhere:  bash training/run_experiments.sh
# Logs (per-epoch train loss and val macro-F1, GloVe coverage): logs/<run>.log
set -euo pipefail
cd "$(dirname "$0")/.."   # repo root
mkdir -p logs

bash training/download_glove.sh
BASELINE=(--hparams training/hparams/baseline.json)
BILSTM=(--hparams training/hparams/bilstm.json)

for seed in 42 43 44; do
    # Averaged-GloVe MLP
    python training/train.py --model baseline "${BASELINE[@]}" --seed "$seed" 2>&1 | tee "logs/baseline_seed$seed.log"
    # Att-BLSTM + line bias
    python training/train.py --model bilstm "${BILSTM[@]}" --seed "$seed" 2>&1 | tee "logs/bilstm_seed$seed.log"
    # Ablations: no line bias / class-weighted loss / clean poems only / mean pooling
    python training/train.py --model bilstm_no_line_bias "${BILSTM[@]}" --seed "$seed" 2>&1 | tee "logs/bilstm_no_line_bias_seed$seed.log"
    python training/train.py --model bilstm "${BILSTM[@]}" --seed "$seed" --class-weights 2>&1 | tee "logs/bilstm_class_weights_seed$seed.log"
    python training/train.py --model bilstm "${BILSTM[@]}" --seed "$seed" --clean-only 2>&1 | tee "logs/bilstm_clean_only_seed$seed.log"
    python training/train.py --model bilstm_mean "${BILSTM[@]}" --seed "$seed" 2>&1 | tee "logs/bilstm_mean_seed$seed.log"
done

python evaluation/evaluate.py 2>&1 | tee logs/evaluate.log
