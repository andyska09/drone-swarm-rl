# 07_central_own_advantage_long

**Question:** Does the central policy of `06_central_own_advantage` reach the catch of the decentralized policy in a 3v1 pool run, when the run has twice the steps?
**Setup:** `chase`, preset `3v1`, as a pool run: one central policy that flies three pursuers and one evader both learn, each side against the older versions of the other.
**Test:** One config. Seeds 0 and 1.
**Runs:** RCI, 2 jobs:

```bash
python3 tools/rci/submit.py --walltime 2:15:00 --seeds 0 1 -- \
    --task chase --preset 3v1 --steps 2.8e9 \
    --set generations=13 \
    --set central_policy=pursuer \
    --set normalize_obs=false --set adaptive_lr=false \
    --set lr=1.25e-4 --set ent_coef=0.001 \
    --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
    --out runs/07_central_own_advantage_long/central
```

- The runs repeat `pool` of `06_central_own_advantage` with one change: 2.8e9 steps in place of 1.4e9.
- The number of phases stays the same. So each side learns for 1e8 steps in each phase, in place of 5e7.
- The decentralized policy with 2.8e9 steps is `decentralized` of `05_central_pool_steps`. Its win rates are 0.307 and 0.557, and it catches 0.917 and 0.945 against `paths`.

## Results

| config | pursuer policy | steps | seed | `caught_e` | `OOB_e` | `crash_e` | `coll_pp` | `time_limit` | `OOB_p` | win rate | `caught_e` against `paths` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `steps1.4e9` of `01_pool_steps` | decentralized | 1.4e9 | 0 | 0.740 | 0.079 | 0.033 | 0.045 | 0.041 | 0.051 | 0.853 | 0.917 |
| `steps1.4e9` of `01_pool_steps` | decentralized | 1.4e9 | 1 | 0.546 | 0.061 | 0.016 | 0.105 | 0.233 | 0.028 | 0.624 | 0.895 |
| `decentralized` of `05_central_pool_steps` | decentralized | 2.8e9 | 0 | 0.286 | 0.017 | 0.004 | 0.089 | 0.572 | 0.018 | 0.307 | 0.917 |
| `decentralized` of `05_central_pool_steps` | decentralized | 2.8e9 | 1 | 0.514 | 0.034 | 0.008 | 0.168 | 0.184 | 0.069 | 0.557 | 0.945 |
| `pool` of `06_central_own_advantage` | central | 1.4e9 | 0 | 0.435 | 0.007 | 0.002 | 0.096 | 0.443 | 0.007 | 0.444 | 0.861 |
| `pool` of `06_central_own_advantage` | central | 1.4e9 | 1 | 0.506 | 0.017 | 0.051 | 0.124 | 0.247 | 0.029 | 0.573 | 0.879 |
| `central` | central | 2.8e9 | 0 | 0.793 | 0.003 | 0.004 | 0.078 | 0.112 | 0.004 | 0.800 | 0.929 |
| `central` | central | 2.8e9 | 1 | 0.323 | 0.083 | 0.005 | 0.237 | 0.070 | 0.279 | 0.411 | 0.918 |
