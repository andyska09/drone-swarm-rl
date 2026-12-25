#!/bin/bash
set -euo pipefail

run() {
    label=$1
    walltime=$2
    seeds=$3
    num_envs=$4
    num_steps=$5
    steps=$6
    python3 tools/rci/submit.py --walltime $walltime --seeds $seeds -- \
        --task chase --preset 3v1 --steps $steps \
        --set generations=13 \
        --set central_policy=pursuer --set central_layernorm=false \
        --set normalize_obs=false --set adaptive_lr=false \
        --set lr=1.25e-4 --set ent_coef=0.001 \
        --set gamma=0.995 --set clip_eps=0.1 \
        --set num_envs=$num_envs --set num_steps=$num_steps \
        --set-env reward.progress=0 \
        --out runs/13_central_sparse_scale/$label
}

run sparse 1:15:00 "0 1" 4096 128 1.4e9
XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 run sparse_x8 4:30:00 "0 1 2 3 4 5 6 7" 16384 256 1.12e10
