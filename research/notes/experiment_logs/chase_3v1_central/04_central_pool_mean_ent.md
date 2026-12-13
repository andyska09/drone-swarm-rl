# 04_central_pool_mean_ent

**Question:** How often do the last three pursuers catch the last evader in a 3v1 pool run, when each std of the central policy gets one third of the entropy weight?
**Setup:** `chase`, preset `3v1`, as a pool run: one central policy that flies three pursuers and one evader both learn, each side against the older versions of the other.
**Test:** One config. Seeds 0 and 1.
**Runs:** RCI, 2 jobs:

```bash
python3 tools/rci/submit.py --walltime 1:30:00 --seeds 0 1 -- \
    --task chase --preset 3v1 --steps 1.4e9 \
    --set generations=13 \
    --set central_policy=pursuer \
    --set normalize_obs=false --set adaptive_lr=false \
    --set lr=1.25e-4 --set ent_coef=0.001 \
    --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
    --out runs/04_central_pool_mean_ent/central
```

- The runs repeat `central` of `03_central_pool` with one change, and it is in the code: the entropy term of the central policy is the mean over the three pursuers. In `03_central_pool` it is the sum.
- So `ent_coef` 0.001 gives each std of the central policy a weight of 0.00033. The evader keeps 0.001.
- With a weight of 0.0003 on each std, the central policy catches 0.952 against the APF evader, in `02_central_clip_ent`.
