#!/bin/bash
set -euo pipefail

SEEDS="0 1 2"
POOL=runs/02_pool_v8_a13/1v1

run() {
    label=$1
    shift
    for pool_run in s0:chase_1v1_v8_a13_s0_20261212-225954_65454e \
                    s1:chase_1v1_v8_a13_s1_20261212-230008_ac893d \
                    s2:chase_1v1_v8_a13_s2_20261212-230024_07eb33; do
        python3 tools/rci/submit.py --walltime 1:00:00 --seeds $SEEDS -- \
            --task chase --preset 1v1_v8_a13 --steps 1e9 \
            --set frozen=$POOL/${pool_run#*:}/pool/evader_13.pkl \
            --set normalize_obs=false --set adaptive_lr=false \
            --set lr=1.25e-4 --set ent_coef=0.001 \
            --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
            "$@" \
            --out runs/03_frozen_evader_1v1/${label}_pool_${pool_run%%:*}
    done
}

run base
