# 03_frozen_evader_1v1

**Question:** How high does one new pursuer with the weak drone `v8_a13` bring its win rate against the last evader of a 1v1 pool run, when it trains against it alone?
**Setup:** `chase`, preset `1v1_v8_a13`: one pursuer with a weak drone of 8 m/s learns to catch one evader of a finished pool run, and the evader does not learn.
**Test:** The seed of the pool run of the evader, three values. Seeds 0 to 2 for the pursuer.
**Runs:** RCI, `tools/rci/sweeps/03_frozen_evader_1v1.sh`, 9 jobs.

- The runs repeat `02_frozen_evader` with one change: one pursuer in place of three.
- The evader is `evader_13` of `02_pool_v8_a13`, config `1v1`.
- Each pursuer starts from random weights and trains for 1e9 steps.
- The result of an evader is the highest win rate over its three pursuers.

## Results

| pool seed | pursuer | `caught_e` | `OOB_e` | `crash_e` | `coll_pp` | `time_limit` | `OOB_p` | win rate | highest |
|---|---|---|---|---|---|---|---|---|---|
| 0 | `pursuer_13` of the pool run | 0.002 | 0.001 | 0.000 | 0.000 | 0.996 | 0.000 | 0.003 | |
| 0 | new, seed 0 | 0.928 | 0.004 | 0.000 | 0.000 | 0.067 | 0.000 | 0.932 | 0.986 |
| 0 | new, seed 1 | 0.985 | 0.000 | 0.000 | 0.000 | 0.014 | 0.000 | 0.986 | 0.986 |
| 0 | new, seed 2 | 0.964 | 0.001 | 0.000 | 0.000 | 0.034 | 0.000 | 0.966 | 0.986 |
| 1 | `pursuer_13` of the pool run | 0.001 | 0.007 | 0.001 | 0.000 | 0.977 | 0.014 | 0.009 | |
| 1 | new, seed 0 | 0.844 | 0.005 | 0.000 | 0.000 | 0.151 | 0.000 | 0.849 | 0.849 |
| 1 | new, seed 1 | 0.001 | 0.001 | 0.000 | 0.000 | 0.996 | 0.000 | 0.003 | 0.849 |
| 1 | new, seed 2 | 0.428 | 0.010 | 0.002 | 0.000 | 0.557 | 0.002 | 0.440 | 0.849 |
| 2 | `pursuer_13` of the pool run | 0.005 | 0.000 | 0.000 | 0.000 | 0.994 | 0.000 | 0.005 | |
| 2 | new, seed 0 | 0.924 | 0.000 | 0.000 | 0.000 | 0.073 | 0.000 | 0.924 | 0.951 |
| 2 | new, seed 1 | 0.951 | 0.000 | 0.000 | 0.000 | 0.048 | 0.000 | 0.951 | 0.951 |
| 2 | new, seed 2 | 0.922 | 0.000 | 0.000 | 0.000 | 0.076 | 0.000 | 0.923 | 0.951 |
