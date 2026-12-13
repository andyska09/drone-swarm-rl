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

## Results

| config | pursuer policy | seed | `caught_e` | `OOB_e` | `crash_e` | `coll_pp` | `time_limit` | `OOB_p` | win rate |
|---|---|---|---|---|---|---|---|---|---|
| `steps1.4e9` of `01_pool_steps` | decentralized | 0 | 0.740 | 0.079 | 0.033 | 0.045 | 0.041 | 0.051 | 0.853 |
| `steps1.4e9` of `01_pool_steps` | decentralized | 1 | 0.546 | 0.061 | 0.016 | 0.105 | 0.233 | 0.028 | 0.624 |
| `central` | central | 0 | 0.167 | 0.021 | 0.005 | 0.208 | 0.520 | 0.070 | 0.193 |
| `central` | central | 1 | 0.057 | 0.223 | 0.004 | 0.072 | 0.542 | 0.100 | 0.284 |
