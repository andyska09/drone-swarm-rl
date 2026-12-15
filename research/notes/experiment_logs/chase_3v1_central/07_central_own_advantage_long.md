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
