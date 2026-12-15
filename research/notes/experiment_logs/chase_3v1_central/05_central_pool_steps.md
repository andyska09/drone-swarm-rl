# 05_central_pool_steps

**Question:** Does the central policy reach the catch of the decentralized policy in a 3v1 pool run, when the run has twice the steps?
**Setup:** `chase`, preset `3v1`, as a pool run: three pursuers and one evader both learn, each side against the older versions of the other. One central policy flies the pursuers, or each pursuer flies the decentralized policy.
**Test:** The policy of the pursuers, two values. Seeds 0 and 1.
**Runs:** RCI, `tools/rci/sweeps/05_central_pool_steps.sh`, 4 jobs.

- `central` repeats `central` of `03_central_pool`, and `decentralized` repeats `steps1.4e9` of `01_pool_steps`. The one change is the steps: 2.8e9 in place of 1.4e9.
- The number of phases stays the same. So each side learns for 1e8 steps in each phase, in place of 5e7.
- Against the APF evader, the central policy catches 0.77 in training after 4e8 steps, in `01_central_apf`. The decentralized policy catches 0.87 after 2e8 steps, in `apf_3v1` of `11_ent_easy`.

## Results

| config | pursuer policy | steps | seed | `caught_e` | `OOB_e` | `crash_e` | `coll_pp` | `time_limit` | `OOB_p` | win rate | `caught_e` against `paths` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `steps1.4e9` of `01_pool_steps` | decentralized | 1.4e9 | 0 | 0.740 | 0.079 | 0.033 | 0.045 | 0.041 | 0.051 | 0.853 | 0.917 |
| `steps1.4e9` of `01_pool_steps` | decentralized | 1.4e9 | 1 | 0.546 | 0.061 | 0.016 | 0.105 | 0.233 | 0.028 | 0.624 | 0.895 |
| `decentralized` | decentralized | 2.8e9 | 0 | 0.286 | 0.017 | 0.004 | 0.089 | 0.572 | 0.018 | 0.307 | 0.917 |
| `decentralized` | decentralized | 2.8e9 | 1 | 0.514 | 0.034 | 0.008 | 0.168 | 0.184 | 0.069 | 0.557 | 0.945 |
| `central` of `03_central_pool` | central | 1.4e9 | 0 | 0.167 | 0.021 | 0.005 | 0.208 | 0.520 | 0.070 | 0.193 | 0.661 |
| `central` of `03_central_pool` | central | 1.4e9 | 1 | 0.057 | 0.223 | 0.004 | 0.072 | 0.542 | 0.100 | 0.284 | 0.481 |
| `central` | central | 2.8e9 | 0 | 0.225 | 0.006 | 0.006 | 0.158 | 0.554 | 0.025 | 0.237 | 0.838 |
| `central` | central | 2.8e9 | 1 | 0.155 | 0.023 | 0.011 | 0.320 | 0.377 | 0.075 | 0.189 | 0.720 |
