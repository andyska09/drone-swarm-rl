# 01_frozen_last

**Question:** How low does a new evader bring the win rate of the last pursuers of a pool run, when it trains against them alone?
**Setup:** `chase`, presets `default` and `3v1`: one evader learns to escape from one pursuer or three pursuers of a finished pool run, and the pursuers do not learn.
**Test:** The pursuer side, two kinds. The seed of its pool run, two values. Seeds 0 to 2 for the evader.
**Runs:** RCI, `tools/rci/sweeps/01_frozen_last.sh`, 12 jobs.

- The pursuers are `pursuer_13` of `00_pool_1v1` and of `01_pool_steps`.
- Each evader starts from random weights and trains for 5e8 steps.
- The result of a pursuer side is its lowest win rate over its three evaders.

## Results

| pursuers | pool seed | evader | `caught_e` | `OOB_e` | `crash_e` | `coll_pp` | `time_limit` | `OOB_p` | win rate | lowest |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | `evader_13` of the pool run | 0.186 | 0.566 | 0.019 | 0.000 | 0.214 | 0.012 | 0.771 | |
| 1 | 0 | new, seed 0 | 0.017 | 0.001 | 0.007 | 0.000 | 0.950 | 0.009 | 0.024 | 0.024 |
| 1 | 0 | new, seed 1 | 0.035 | 0.000 | 0.005 | 0.000 | 0.932 | 0.005 | 0.041 | 0.024 |
| 1 | 0 | new, seed 2 | 0.019 | 0.000 | 0.014 | 0.000 | 0.930 | 0.007 | 0.034 | 0.024 |
| 1 | 1 | `evader_13` of the pool run | 0.078 | 0.045 | 0.005 | 0.000 | 0.790 | 0.070 | 0.128 | |
| 1 | 1 | new, seed 0 | 0.019 | 0.014 | 0.004 | 0.000 | 0.931 | 0.023 | 0.036 | 0.025 |
| 1 | 1 | new, seed 1 | 0.016 | 0.009 | 0.002 | 0.000 | 0.942 | 0.023 | 0.026 | 0.025 |
| 1 | 1 | new, seed 2 | 0.008 | 0.013 | 0.004 | 0.000 | 0.850 | 0.108 | 0.025 | 0.025 |
| 3 | 0 | `evader_13` of the pool run | 0.740 | 0.079 | 0.033 | 0.045 | 0.041 | 0.051 | 0.853 | |
| 3 | 0 | new, seed 0 | 0.044 | 0.002 | 0.005 | 0.408 | 0.521 | 0.012 | 0.050 | 0.036 |
| 3 | 0 | new, seed 1 | 0.041 | 0.001 | 0.003 | 0.475 | 0.472 | 0.004 | 0.045 | 0.036 |
| 3 | 0 | new, seed 2 | 0.027 | 0.006 | 0.003 | 0.417 | 0.535 | 0.006 | 0.036 | 0.036 |
| 3 | 1 | `evader_13` of the pool run | 0.546 | 0.061 | 0.016 | 0.105 | 0.233 | 0.028 | 0.624 | |
| 3 | 1 | new, seed 0 | 0.047 | 0.000 | 0.004 | 0.038 | 0.875 | 0.032 | 0.051 | 0.051 |
| 3 | 1 | new, seed 1 | 0.048 | 0.002 | 0.005 | 0.033 | 0.017 | 0.894 | 0.055 | 0.051 |
| 3 | 1 | new, seed 2 | 0.040 | 0.007 | 0.004 | 0.027 | 0.002 | 0.920 | 0.051 | 0.051 |
