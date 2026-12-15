# 06_central_own_advantage

**Question:** Does the central policy learn as well as the decentralized policy, when each pursuer has its own advantage in the PPO update?
**Setup:** `chase`, one central policy learns to fly three pursuers that catch one evader: in preset `apf_3v1` the APF pilot flies the evader, and in preset `3v1` the evader learns too, as a pool run.
**Test:** The evader, two values. Seeds 0 and 1.
**Runs:** RCI, `tools/rci/sweeps/06_central_own_advantage.sh`, 4 jobs.

- `apf` repeats `central` of `01_central_apf`, and `pool` repeats `central` of `03_central_pool`. The change is in the code.
- Each pursuer now has its own advantage, PPO ratio and entropy, over its own 4 actions, as in the decentralized policy. In `01_central_apf` and `03_central_pool`, all 12 actions had one advantage, the sum over the three pursuers, and one PPO ratio.
- The three pursuers now share 4 stds. In `01_central_apf` and `03_central_pool`, each of the 12 actions had its own.
- The decentralized policy catches 0.953 against the APF evader, in `apf_3v1` of `11_ent_easy`. Its win rates in the pool run are 0.853 and 0.624, in `steps1.4e9` of `01_pool_steps`.
