#!/bin/bash
set -euo pipefail

SEEDS="0 1"

run() {
    label=$1
    clip=$2
    ent=$3
    python3 tools/rci/submit.py --walltime 1:00:00 --seeds $SEEDS -- \
        --task chase --preset apf_3v1 --steps 5e8 \
        --set central_policy=pursuer \
        --set normalize_obs=false --set adaptive_lr=false \
        --set lr=1.25e-4 --set ent_coef=$ent \
        --set gamma=0.995 --set clip_eps=$clip --set num_steps=128 \
        --out runs/02_central_clip_ent/$label
}

run clip0.2 0.2 0.001
run ent0.0003 0.1 0.0003
run clip0.2_ent0.0003 0.2 0.0003
