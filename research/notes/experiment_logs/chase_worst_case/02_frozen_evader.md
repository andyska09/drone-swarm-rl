# 02_frozen_evader

**Question:** How high do new pursuers with the weak drone `v8_a13` bring their win rate against the last evader of a pool run, when they train against it alone?
**Setup:** `chase`, preset `3v1_v8_a13`: three pursuers with a weak drone of 8 m/s learn to catch one evader of a finished pool run, and the evader does not learn.
**Test:** The seed of the pool run of the evader, three values. Seeds 0 to 2 for the pursuers.
**Runs:** RCI, `tools/rci/sweeps/02_frozen_evader.sh`, 9 jobs.

- The evader is `evader_13` of `02_pool_v8_a13`, config `3v1`.
- Each team of pursuers starts from random weights and trains for 1e9 steps.
- The result of an evader is the highest win rate over its three teams.

## Results

| pool seed | pursuers | `caught_e` | `OOB_e` | `crash_e` | `coll_pp` | `time_limit` | `OOB_p` | win rate | highest |
|---|---|---|---|---|---|---|---|---|---|
| 0 | `pursuer_13` of the pool run | 0.004 | 0.000 | 0.004 | 0.086 | 0.904 | 0.002 | 0.008 | |
| 0 | new, seed 0 | 0.359 | 0.000 | 0.002 | 0.018 | 0.604 | 0.004 | 0.362 | 0.946 |
| 0 | new, seed 1 | 0.930 | 0.000 | 0.003 | 0.024 | 0.035 | 0.000 | 0.933 | 0.946 |
| 0 | new, seed 2 | 0.942 | 0.001 | 0.003 | 0.016 | 0.028 | 0.000 | 0.946 | 0.946 |
| 1 | `pursuer_13` of the pool run | 0.008 | 0.000 | 0.000 | 0.134 | 0.852 | 0.004 | 0.009 | |
| 1 | new, seed 0 | 0.806 | 0.000 | 0.002 | 0.016 | 0.165 | 0.008 | 0.808 | 0.878 |
| 1 | new, seed 1 | 0.825 | 0.000 | 0.001 | 0.015 | 0.157 | 0.001 | 0.826 | 0.878 |
| 1 | new, seed 2 | 0.877 | 0.000 | 0.001 | 0.019 | 0.097 | 0.000 | 0.878 | 0.878 |
| 2 | `pursuer_13` of the pool run | 0.045 | 0.000 | 0.005 | 0.094 | 0.848 | 0.004 | 0.050 | |
| 2 | new, seed 0 | 0.930 | 0.000 | 0.007 | 0.031 | 0.028 | 0.002 | 0.937 | 0.966 |
| 2 | new, seed 1 | 0.949 | 0.000 | 0.007 | 0.029 | 0.010 | 0.000 | 0.956 | 0.966 |
| 2 | new, seed 2 | 0.956 | 0.000 | 0.010 | 0.021 | 0.005 | 0.000 | 0.966 | 0.966 |
