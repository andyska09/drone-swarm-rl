# 10_central_attention_pool

**Question:** Does the central policy with attention reach a higher worst-case win rate `W` than the decentralized policy, in a 3v1 pool run?
**Setup:** `chase`, preset `3v1`, as a pool run: one central policy that flies three pursuers and one evader both learn, each side against the older versions of the other.
**Test:** The steps of the pool run, two values, with the score after each run. Seeds 0 and 1. And the score alone, on the two seeds of a decentralized pool run.
**Runs:** RCI, `tools/rci/sweeps/10_central_attention_pool.sh`, 6 jobs.

- The pool runs repeat `central` of `08_central_sorted` and `central` of `07_central_own_advantage_long` with one change, in the code. The central policy is now the attention network of [chase 3v1](../../tasks/task_chase_3v1.md), part "Central policy".
- With 2.8e9 steps, the number of phases stays the same. So each side learns for 1e8 steps in each phase, in place of 5e7.
- The score is in [chase 3v1](../../tasks/task_chase_3v1.md), part "The worst-case win rate": 5 new evaders train against the last pursuers, and `W` is the win rate of the pursuers against the strongest of them.
- Two jobs run only the score, on the two runs of `steps1.4e9` of `01_pool_steps`. They give the `W` of the decentralized policy.
- In `01_frozen_last`, the same decentralized pursuers met 3 new evaders. Their lowest win rates were 0.036 and 0.051.
