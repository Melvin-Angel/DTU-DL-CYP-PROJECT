#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p outputs/task2

jobs=(
  "regression regression_batch256 train.batch_size=256"
  "regression regression_weight_decay_3e2 train.batch_size=128 train.weight_decay=3e-2"
  "classification classification_batch256 train.batch_size=256"
  "classification classification_weight_decay_1e3_batch128 train.batch_size=128 train.weight_decay=1e-3"
  "classification classification_weight_decay_1e4_batch128 train.batch_size=128 train.weight_decay=1e-4"
)

for item in "${jobs[@]}"; do
    read -r task setting overrides <<< "$item"
    job_name="morgan_${setting}"
    run_dir="runs/${task}/morgan_mlp/${job_name}"
    echo "Submitting ${job_name}: ${overrides}"
    bsub -o outputs/task2/cyp_%J.out -e outputs/task2/cyp_%J.err -J "$job_name" \
        -env "MODEL=morgan_mlp, TASK=${task}, OVERRIDES=model.readout_lr=1e-3 ${overrides} hydra.run.dir=${run_dir}" \
        < finetune.sh
done
