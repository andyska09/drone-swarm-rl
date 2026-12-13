# 03_pool_no_reset

**Question:** How often do the last pursuers catch the last evader in a pool run, when no phase resets the std?
**Setup:** `chase`, presets `default` and `3v1`, as a pool run: one pursuer or three pursuers and one evader both learn, each side against the older versions of the other.
**Test:** The number of pursuers, two values. Seeds 0 and 1.
**Runs:** RCI, 4 jobs:

```bash
python3 tools/rci/submit.py --walltime 1:00:00 --seeds 0 1 -- \
    --task chase --preset default --steps 1.4e9 \
    --set generations=13 --set reset_std=false \
    --set normalize_obs=false --set adaptive_lr=false \
    --set lr=1.25e-4 --set ent_coef=0.001 \
    --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
    --out runs/03_pool_no_reset/1v1

python3 tools/rci/submit.py --walltime 1:00:00 --seeds 0 1 -- \
    --task chase --preset 3v1 --steps 1.4e9 \
    --set generations=13 --set reset_std=false \
    --set normalize_obs=false --set adaptive_lr=false \
    --set lr=1.25e-4 --set ent_coef=0.001 \
    --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
    --out runs/03_pool_no_reset/3v1
```

- The runs repeat `00_pool_1v1` and `01_pool_steps` with one change: `reset_std=false`.
- With `reset_std=true`, the side that learns starts each phase with a std of 1.0 for each action. With `reset_std=false`, it keeps the std from the end of its last phase.
- In `00_pool_1v1` and `01_pool_steps`, the std of the pursuers falls from 1.0 to between 0.83 and 0.92 in a phase. The std of the evader ends a phase between 0.95 and 1.08.
