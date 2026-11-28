#!/bin/bash
set -euo pipefail

SEEDS="0 1"

run() {
    label=$1
    shift
    python3 tools/rci/submit.py --walltime 1:00:00 --seeds $SEEDS -- \
        --task chase --preset apf_3v1_weak --steps 5e8 \
        --set normalize_obs=false --set adaptive_lr=false \
        --set lr=1.25e-4 --set ent_coef=0.001 \
        --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
        --set-env weak_max_rpm=4679 --set-env weak_air_resistance_coeff=4.244 \
        "$@" \
        --out runs/15_contact_price/$label
}

run coll_pp0 --set-env reward.coll_pp=0
run net_kills_false --set-env net_kills=false
run no_contact --set-env net_kills=false --set-env collision_dist=0
