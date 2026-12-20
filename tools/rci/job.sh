#!/bin/bash
# SLURM job for one run/train.py call. Submit with submit.py, which sets every
# resource on the sbatch line and passes the train.py arguments to this script.
# With --score as the first argument, the job also runs run/score.py on the run.
# With --score-only <run>, it runs only run/score.py on that finished pool run.
# Results go straight into runs/ in the repo on /mnt/personal.

# The python of the venv needs this module at run time.
ml Python/3.12.3-GCCcore-13.3.0
set -euo pipefail

PYTHON=/mnt/personal/$USER/drone-swarm-env/bin/python

echo "=== $SLURM_JOB_ID  $(hostname -f)  $(date) ==="
echo "ARGS: $*"
nvidia-smi -L
# A node with a stuck GPU hangs here until the walltime ends.
timeout 300 "$PYTHON" -c "import jax; print(jax.devices())"

SCORE=no
if [ "${1:-}" = "--score" ] || [ "${1:-}" = "--score-only" ]; then
    SCORE=$1
    shift
fi

if [ "$SCORE" = "--score-only" ]; then
    RUN=$1
else
    "$PYTHON" run/train.py "$@"

    # train.py ends with the line "wrote <run folder>", and submit.py sends it to this log.
    RUN=$(grep '^wrote ' "logs/$SLURM_JOB_ID.out" | tail -n 1 | cut -d ' ' -f 2)
    "$PYTHON" run/eval.py "$RUN" --episodes 4096

    # Only a pool run has the pool/ folder that matrix.py reads.
    if [ -d "$RUN/pool" ]; then
        "$PYTHON" run/matrix.py "$RUN"
    fi
fi

# The score is last, so a job that runs out of time in it keeps the run, its eval and its matrix.
if [ "$SCORE" != "no" ]; then
    "$PYTHON" run/score.py "$RUN"
fi

echo "=== done $(date) ==="
