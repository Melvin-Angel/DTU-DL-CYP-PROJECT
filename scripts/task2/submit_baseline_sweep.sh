#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p outputs/task2

submit_job() {
    local task="$1"
    local setting="$2"
    local learning_rate="$3"
    local job_name="morgan_${task}_${setting}"
    local run_dir="runs/${task}/morgan_mlp/${job_name}"

    echo "Submitting ${job_name} (readout learning rate ${learning_rate})"
    bsub -o outputs/task2/cyp_%J.out -e outputs/task2/cyp_%J.err -J "$job_name" \
        -env "MODEL=morgan_mlp, TASK=${task}, OVERRIDES=model.readout_lr=${learning_rate} hydra.run.dir=${run_dir}" \
        < finetune.sh
}

submit_job regression default 1e-3
submit_job regression low_lr 3e-4
submit_job classification default 1e-3
submit_job classification low_lr 3e-4
