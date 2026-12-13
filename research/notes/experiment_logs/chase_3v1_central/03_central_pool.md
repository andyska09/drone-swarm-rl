# 03_central_pool

**Question:** How often do the last three pursuers catch the last evader in a 3v1 pool run, when one central policy flies the pursuers?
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
    --out runs/03_central_pool/central
```

- The runs repeat `steps1.4e9` of `01_pool_steps` with one change: the central policy.
- With this `ent_coef`, the central policy catches 0.872 against the APF evader, and the std of its actions stays near 1.0, in `01_central_apf`.
