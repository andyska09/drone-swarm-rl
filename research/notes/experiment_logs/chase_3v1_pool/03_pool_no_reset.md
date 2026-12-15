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

## Results

| config | pursuers | `reset_std` | seed | `caught_e` | `OOB_e` | `crash_e` | `coll_pp` | `time_limit` | `OOB_p` | win rate |
|---|---|---|---|---|---|---|---|---|---|---|
| `base` of `00_pool_1v1` | 1 | true | 0 | 0.186 | 0.566 | 0.019 | 0.000 | 0.214 | 0.012 | 0.771 |
| `base` of `00_pool_1v1` | 1 | true | 1 | 0.078 | 0.045 | 0.005 | 0.000 | 0.790 | 0.070 | 0.128 |
| `1v1` | 1 | false | 0 | 0.053 | 0.020 | 0.007 | 0.000 | 0.884 | 0.032 | 0.079 |
| `1v1` | 1 | false | 1 | 0.026 | 0.012 | 0.101 | 0.000 | 0.824 | 0.004 | 0.139 |
| `steps1.4e9` of `01_pool_steps` | 3 | true | 0 | 0.740 | 0.079 | 0.033 | 0.045 | 0.041 | 0.051 | 0.853 |
| `steps1.4e9` of `01_pool_steps` | 3 | true | 1 | 0.546 | 0.061 | 0.016 | 0.105 | 0.233 | 0.028 | 0.624 |
| `3v1` | 3 | false | 0 | 0.500 | 0.056 | 0.018 | 0.142 | 0.105 | 0.103 | 0.574 |
| `3v1` | 3 | false | 1 | 0.706 | 0.051 | 0.013 | 0.035 | 0.171 | 0.022 | 0.770 |
