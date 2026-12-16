# 06_central_own_advantage

**Question:** Does the central policy learn as well as the decentralized policy, when each pursuer has its own advantage in the PPO update?
**Setup:** `chase`, one central policy learns to fly three pursuers that catch one evader: in preset `apf_3v1` the APF pilot flies the evader, and in preset `3v1` the evader learns too, as a pool run.
**Test:** The evader, two values. Seeds 0 and 1.
**Runs:** RCI, `tools/rci/sweeps/06_central_own_advantage.sh`, 4 jobs.

- `apf` repeats `central` of `01_central_apf`, and `pool` repeats `central` of `03_central_pool`. The change is in the code.
- Each pursuer now has its own advantage, PPO ratio and entropy, over its own 4 actions, as in the decentralized policy. In `01_central_apf` and `03_central_pool`, all 12 actions had one advantage, the sum over the three pursuers, and one PPO ratio.
- The three pursuers now share 4 stds. In `01_central_apf` and `03_central_pool`, each of the 12 actions had its own.
- The decentralized policy catches 0.953 against the APF evader, in `apf_3v1` of `11_ent_easy`. Its win rates in the pool run are 0.853 and 0.624, in `steps1.4e9` of `01_pool_steps`.

## Results

| config | evader | pursuer policy | seed | `caught_e` | `OOB_e` | `crash_e` | `coll_pp` | `time_limit` | `OOB_p` | win rate | `caught_e` against `paths` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `apf_3v1` of `11_ent_easy` | APF | decentralized | 0 | 0.958 | 0.000 | 0.000 | 0.042 | 0.000 | 0.000 | 0.958 | |
| `apf_3v1` of `11_ent_easy` | APF | decentralized | 1 | 0.949 | 0.000 | 0.000 | 0.048 | 0.000 | 0.002 | 0.949 | |
| `central` of `01_central_apf` | APF | central, sum of the advantages | 0 | 0.930 | 0.000 | 0.000 | 0.057 | 0.000 | 0.007 | 0.930 | |
| `central` of `01_central_apf` | APF | central, sum of the advantages | 1 | 0.815 | 0.000 | 0.000 | 0.151 | 0.020 | 0.011 | 0.815 | |
| `apf` | APF | central, own advantage | 0 | 0.860 | 0.000 | 0.000 | 0.091 | 0.032 | 0.011 | 0.860 | |
| `apf` | APF | central, own advantage | 1 | 0.932 | 0.000 | 0.000 | 0.064 | 0.000 | 0.002 | 0.932 | |
| `steps1.4e9` of `01_pool_steps` | pool | decentralized | 0 | 0.740 | 0.079 | 0.033 | 0.045 | 0.041 | 0.051 | 0.853 | 0.917 |
| `steps1.4e9` of `01_pool_steps` | pool | decentralized | 1 | 0.546 | 0.061 | 0.016 | 0.105 | 0.233 | 0.028 | 0.624 | 0.895 |
| `central` of `03_central_pool` | pool | central, sum of the advantages | 0 | 0.167 | 0.021 | 0.005 | 0.208 | 0.520 | 0.070 | 0.193 | 0.661 |
| `central` of `03_central_pool` | pool | central, sum of the advantages | 1 | 0.057 | 0.223 | 0.004 | 0.072 | 0.542 | 0.100 | 0.284 | 0.481 |
| `pool` | pool | central, own advantage | 0 | 0.435 | 0.007 | 0.002 | 0.096 | 0.443 | 0.007 | 0.444 | 0.861 |
| `pool` | pool | central, own advantage | 1 | 0.506 | 0.017 | 0.051 | 0.124 | 0.247 | 0.029 | 0.573 | 0.879 |
