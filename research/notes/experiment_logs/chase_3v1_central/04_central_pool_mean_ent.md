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

## Results

| config | pursuer policy | entropy weight on each std of the pursuers | seed | `caught_e` | `OOB_e` | `crash_e` | `coll_pp` | `time_limit` | `OOB_p` | win rate |
|---|---|---|---|---|---|---|---|---|---|---|
| `steps1.4e9` of `01_pool_steps` | decentralized | 0.001 | 0 | 0.740 | 0.079 | 0.033 | 0.045 | 0.041 | 0.051 | 0.853 |
| `steps1.4e9` of `01_pool_steps` | decentralized | 0.001 | 1 | 0.546 | 0.061 | 0.016 | 0.105 | 0.233 | 0.028 | 0.624 |
| `central` of `03_central_pool` | central | 0.001 | 0 | 0.167 | 0.021 | 0.005 | 0.208 | 0.520 | 0.070 | 0.193 |
| `central` of `03_central_pool` | central | 0.001 | 1 | 0.057 | 0.223 | 0.004 | 0.072 | 0.542 | 0.100 | 0.284 |
| `central` | central | 0.00033 | 0 | 0.040 | 0.013 | 0.005 | 0.228 | 0.656 | 0.045 | 0.058 |
| `central` | central | 0.00033 | 1 | 0.248 | 0.000 | 0.007 | 0.413 | 0.307 | 0.011 | 0.255 |
