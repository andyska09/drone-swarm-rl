#!/bin/bash
set -euo pipefail

SEEDS="0 1"
DECENTRALIZED="chase_3v1_s0_20261126-000128_24efeb chase_3v1_s1_20261126-000140_bc2289"

run() {
    label=$1
    steps=$2
    python3 tools/rci/submit.py --walltime 3:59:00 --score --seeds $SEEDS -- \
        --task chase --preset 3v1 --steps $steps \
        --set generations=13 \
        --set central_policy=pursuer \
        --set normalize_obs=false --set adaptive_lr=false \
        --set lr=1.25e-4 --set ent_coef=0.001 \
        --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
        --out runs/10_central_attention_pool/$label
}

run steps1.4e9 1.4e9
run steps2.8e9 2.8e9

for name in $DECENTRALIZED; do
    python3 tools/rci/submit.py --walltime 2:00:00 --score-only runs/01_pool_steps/steps1.4e9/$name
done
