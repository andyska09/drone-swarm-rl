# 06_long_phases

**Question:** Do the last pursuers with the weak drone `v8_a13` win against the evader of the phase before, when a pool run has 4 long phases in place of 14 short ones?
**Setup:** `chase`, presets `1v1_v8_a13` and `3v1_v8_a13`, as a pool run: one pursuer or three pursuers with a weak drone of 8 m/s and one evader both learn, each side against the older versions of the other.
**Test:** The number of pursuers, two values. Seeds 0 to 2.
**Runs:** RCI, 6 jobs:

```bash
python3 tools/rci/submit.py --walltime 2:15:00 --seeds 0 1 2 -- \
    --task chase --preset 1v1_v8_a13 --steps 2.8e9 \
    --set generations=3 \
    --set normalize_obs=false --set adaptive_lr=false \
    --set lr=1.25e-4 --set ent_coef=0.001 \
    --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
    --out runs/06_long_phases/1v1

python3 tools/rci/submit.py --walltime 2:15:00 --seeds 0 1 2 -- \
    --task chase --preset 3v1_v8_a13 --steps 2.8e9 \
    --set generations=3 \
    --set normalize_obs=false --set adaptive_lr=false \
    --set lr=1.25e-4 --set ent_coef=0.001 \
    --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
    --out runs/06_long_phases/3v1
```

- The runs repeat `02_pool_v8_a13` with two changes: `generations=3` in place of 13, and 2.8e9 steps in place of 1.4e9.
- So each side learns for 3.5e8 steps in each phase, in place of 5e7.
- The pool is also smaller. In the last phase, the pursuers train against `paths` and three evaders, in place of `paths` and 13 evaders.
- The last pursuers are `pursuer_03`, and the evader of the phase before is `evader_02`. `pursuer_03` trains against `evader_02`, but never against `evader_03`.
- In `02_pool_v8_a13`, `pursuer_13` wins about 0.01 against `evader_12` in five of the six runs, and 0.32 in the sixth.
