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
