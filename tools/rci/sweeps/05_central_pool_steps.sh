#!/bin/bash
set -euo pipefail

SEEDS="0 1"

run() {
    label=$1
    shift
    python3 tools/rci/submit.py --walltime 2:15:00 --seeds $SEEDS -- \
        --task chase --preset 3v1 --steps 2.8e9 \
        --set generations=13 \
        --set normalize_obs=false --set adaptive_lr=false \
        --set lr=1.25e-4 --set ent_coef=0.001 \
        --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
        "$@" \
        --out runs/05_central_pool_steps/$label
}

run central --set central_policy=pursuer
run decentralized
