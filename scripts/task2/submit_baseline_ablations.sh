#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p outputs/task2

submit_job() {
    local task="$1"
    local setting="$2"
    local overrides="$3"
    local job_name="morgan_${task}_${setting}"
    local run_dir="runs/${task}/morgan_mlp/${job_name}"

    echo "Submitting ${job_name} (${overrides})"
    bsub -o outputs/task2/cyp_%J.out -e outputs/task2/cyp_%J.err -J "$job_name" \
        -env "MODEL=morgan_mlp, TASK=${task}, OVERRIDES=model.readout_lr=1e-3 ${overrides} hydra.run.dir=${run_dir}" \
        < finetune.sh
}

for task in regression classification; do
    submit_job "$task" arch_small "readout.hidden_dim=256 readout.num_layers=2"
    submit_job "$task" batch128 "train.batch_size=128"
    submit_job "$task" weight_decay_1e3 "train.weight_decay=1e-3"
done
