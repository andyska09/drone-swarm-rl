# 08_central_sorted

**Question:** Does the central policy reach the catch of the decentralized policy in a 3v1 pool run, when its input lists the pursuers by their distance to the evader?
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
    --out runs/08_central_sorted/central
```

- The runs repeat `pool` of `06_central_own_advantage` with one change, and it is in the code.
- At each step, the input now lists the pursuer that is nearest to the evader first and the farthest one last. Each pursuer still gets its own 4 actions. In `06_central_own_advantage`, the order is always pursuer 1, 2, 3.
- So the same situation gives the same actions, for each order of the three pursuers.
- In `06_central_own_advantage`, one pursuer makes 0.74 and 0.90 of the catches against the last evader.

## Results

| config | pursuer policy | steps | seed | `caught_e` | `OOB_e` | `crash_e` | `coll_pp` | `time_limit` | `OOB_p` | win rate | `caught_e` against `paths` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `steps1.4e9` of `01_pool_steps` | decentralized | 1.4e9 | 0 | 0.740 | 0.079 | 0.033 | 0.045 | 0.041 | 0.051 | 0.853 | 0.917 |
| `steps1.4e9` of `01_pool_steps` | decentralized | 1.4e9 | 1 | 0.546 | 0.061 | 0.016 | 0.105 | 0.233 | 0.028 | 0.624 | 0.895 |
| `pool` of `06_central_own_advantage` | central | 1.4e9 | 0 | 0.435 | 0.007 | 0.002 | 0.096 | 0.443 | 0.007 | 0.444 | 0.861 |
| `pool` of `06_central_own_advantage` | central | 1.4e9 | 1 | 0.506 | 0.017 | 0.051 | 0.124 | 0.247 | 0.029 | 0.573 | 0.879 |
| `central` | central, sorted | 1.4e9 | 0 | 0.543 | 0.037 | 0.034 | 0.080 | 0.237 | 0.056 | 0.614 | 0.894 |
| `central` | central, sorted | 1.4e9 | 1 | 0.863 | 0.001 | 0.001 | 0.038 | 0.074 | 0.006 | 0.865 | 0.882 |
