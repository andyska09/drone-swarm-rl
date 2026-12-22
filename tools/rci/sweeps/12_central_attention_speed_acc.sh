#!/bin/bash
set -euo pipefail

SEEDS="0 1"

run() {
    label=$1
    max_rpm=$2
    drag=$3
    python3 tools/rci/submit.py --walltime 1:30:00 --seeds $SEEDS -- \
        --task chase --preset 3v1_v8_a13 --steps 1.4e9 \
        --set generations=13 \
        --set central_policy=pursuer --set central_layernorm=false \
        --set normalize_obs=false --set adaptive_lr=false \
        --set lr=1.25e-4 --set ent_coef=0.001 \
        --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
        --set-env weak_max_rpm=$max_rpm --set-env weak_air_resistance_coeff=$drag \
        --out runs/12_central_attention_speed_acc/$label
}

run v16_a13 5528 0.531
run v24_a13 5528 0.236
run v16_a20 6412 0.796
run v24_a20 6412 0.354
run v16_a31 7800 1.252
run v24_a31 7800 0.556
