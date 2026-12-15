#!/bin/bash
set -euo pipefail

SEEDS="0 1"

run() {
    label=$1
    preset=$2
    steps=$3
    walltime=$4
    shift 4
    python3 tools/rci/submit.py --walltime $walltime --seeds $SEEDS -- \
        --task chase --preset $preset --steps $steps \
        --set central_policy=pursuer \
        --set normalize_obs=false --set adaptive_lr=false \
        --set lr=1.25e-4 --set ent_coef=0.001 \
        --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
        "$@" \
        --out runs/06_central_own_advantage/$label
}

run apf apf_3v1 5e8 1:00:00
run pool 3v1 1.4e9 1:30:00 --set generations=13
