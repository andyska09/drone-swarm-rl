#!/bin/bash
set -euo pipefail

SEEDS="0 1 2"

run() {
    label=$1
    shift
    python3 tools/rci/submit.py --walltime 1:45:00 --seeds $SEEDS -- \
        --task chase --preset 3v1_v8_a13 --steps 2.3e9 \
        --set generations=13 --set first_phase_steps=500000000 \
        --set normalize_obs=false --set adaptive_lr=false \
        --set lr=1.25e-4 --set ent_coef=0.001 \
        --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
        "$@" \
        --out runs/04_long_phase_0/$label
}

run reset
run no_reset --set reset_std=false
