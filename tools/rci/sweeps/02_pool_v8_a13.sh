#!/bin/bash
set -euo pipefail

SEEDS="0 1 2"

run() {
    label=$1
    preset=$2
    python3 tools/rci/submit.py --walltime 1:00:00 --seeds $SEEDS -- \
        --task chase --preset $preset --steps 1.4e9 \
        --set generations=13 \
        --set normalize_obs=false --set adaptive_lr=false \
        --set lr=1.25e-4 --set ent_coef=0.001 \
        --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
        --out runs/02_pool_v8_a13/$label
}

run 1v1 1v1_v8_a13
run 3v1 3v1_v8_a13
