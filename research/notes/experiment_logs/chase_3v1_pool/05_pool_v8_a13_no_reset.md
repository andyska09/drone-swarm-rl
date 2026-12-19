# 05_pool_v8_a13_no_reset

**Question:** How often do the last three pursuers with the weak drone `v8_a13` catch the last evader in a pool run, when no phase resets the std?
**Setup:** `chase`, preset `3v1_v8_a13`, as a pool run: three pursuers with a weak drone of 8 m/s and one evader both learn, each side against the older versions of the other.
**Test:** One config. Seeds 0 to 2.
**Runs:** RCI, 3 jobs:

```bash
python3 tools/rci/submit.py --walltime 1:00:00 --seeds 0 1 2 -- \
    --task chase --preset 3v1_v8_a13 --steps 1.4e9 \
    --set generations=13 --set reset_std=false \
    --set normalize_obs=false --set adaptive_lr=false \
    --set lr=1.25e-4 --set ent_coef=0.001 \
    --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
    --out runs/05_pool_v8_a13_no_reset/3v1
```

- The runs repeat config `3v1` of `02_pool_v8_a13` with one change: `reset_std=false`. Each side keeps the std from the end of its last phase.
- Every phase has 5e7 steps for each side. In `no_reset` of `04_long_phase_0`, phase 0 has 5e8.
- In `02_pool_v8_a13`, the std of the three pursuers ends each phase between 0.82 and 0.92.

## Results

| config | `reset_std` | seed | `caught_e` | `OOB_e` | `crash_e` | `coll_pp` | `time_limit` | `OOB_p` | win rate | `pursuer_13` against `paths` |
|---|---|---|---|---|---|---|---|---|---|---|
| `3v1` of `02_pool_v8_a13` | true | 0 | 0.004 | 0.000 | 0.004 | 0.086 | 0.904 | 0.002 | 0.008 | 0.351 |
| `3v1` of `02_pool_v8_a13` | true | 1 | 0.008 | 0.000 | 0.000 | 0.134 | 0.852 | 0.004 | 0.009 | 0.190 |
| `3v1` of `02_pool_v8_a13` | true | 2 | 0.045 | 0.000 | 0.005 | 0.094 | 0.848 | 0.004 | 0.050 | 0.107 |
| `3v1` | false | 0 | 0.133 | 0.000 | 0.104 | 0.131 | 0.625 | 0.000 | 0.237 | 0.629 |
| `3v1` | false | 1 | 0.053 | 0.001 | 0.086 | 0.074 | 0.771 | 0.005 | 0.141 | 0.672 |
| `3v1` | false | 2 | 0.012 | 0.012 | 0.021 | 0.118 | 0.829 | 0.003 | 0.046 | 0.579 |
