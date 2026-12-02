#!/bin/bash
set -euo pipefail

SEEDS="2 3 4 5 6"

run() {
    label=$1
    shift
    for r_wall in 7.5 5 2.5; do
        python3 tools/rci/submit.py --walltime 1:00:00 --seeds $SEEDS -- \
            --task chase --steps 1e9 \
            --set normalize_obs=false --set adaptive_lr=false \
            --set lr=1.25e-4 --set ent_coef=0.001 \
            --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
            --set-env weak_max_rpm=4679 --set-env weak_air_resistance_coeff=4.244 \
            --set-env apf_r_wall=$r_wall --set-env apf_mean_push=true \
            "$@" \
            --out runs/26_apf_mean_push/${label}_r_wall$r_wall
    done
}

run one --preset apf_1v1_weak
run own --preset apf_3v1_weak --set-env team_catch=false
