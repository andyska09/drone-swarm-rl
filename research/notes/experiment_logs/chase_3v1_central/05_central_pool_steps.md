# 05_central_pool_steps

**Question:** Does the central policy reach the catch of the decentralized policy in a 3v1 pool run, when the run has twice the steps?
**Setup:** `chase`, preset `3v1`, as a pool run: three pursuers and one evader both learn, each side against the older versions of the other. One central policy flies the pursuers, or each pursuer flies the decentralized policy.
**Test:** The policy of the pursuers, two values. Seeds 0 and 1.
**Runs:** RCI, `tools/rci/sweeps/05_central_pool_steps.sh`, 4 jobs.

- `central` repeats `central` of `03_central_pool`, and `decentralized` repeats `steps1.4e9` of `01_pool_steps`. The one change is the steps: 2.8e9 in place of 1.4e9.
- The number of phases stays the same. So each side learns for 1e8 steps in each phase, in place of 5e7.
- Against the APF evader, the central policy catches 0.77 in training after 4e8 steps, in `01_central_apf`. The decentralized policy catches 0.87 after 2e8 steps, in `apf_3v1` of `11_ent_easy`.
