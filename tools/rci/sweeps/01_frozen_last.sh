#!/bin/bash
set -euo pipefail

SEEDS="0 1 2"

run() {
    label=$1
    preset=$2
    pool_run=$3
    python3 tools/rci/submit.py --walltime 1:00:00 --seeds $SEEDS -- \
        --task chase --preset $preset --steps 5e8 \
        --set frozen=$pool_run/pool/pursuer_13.pkl \
        --set normalize_obs=false --set adaptive_lr=false \
        --set lr=1.25e-4 --set ent_coef=0.001 \
        --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
        --out runs/01_frozen_last/$label
}

run 1v1_pool_s0 default runs/00_pool_1v1/base/chase_default_s0_20261126-103214_679f1d
run 1v1_pool_s1 default runs/00_pool_1v1/base/chase_default_s1_20261126-103217_b7b27e
run 3v1_pool_s0 3v1 runs/01_pool_steps/steps1.4e9/chase_3v1_s0_20261126-000128_24efeb
run 3v1_pool_s1 3v1 runs/01_pool_steps/steps1.4e9/chase_3v1_s1_20261126-000140_bc2289
