# 02_pool_v8_a13

**Question:** How often do the last pursuers catch the last evader in a pool run, when the pursuers fly the weak drone `v8_a13`?
**Setup:** `chase`, presets `1v1_v8_a13` and `3v1_v8_a13`, as a pool run: one pursuer or three pursuers with a weak drone of 8 m/s and one evader both learn, each side against the older versions of the other.
**Test:** The number of pursuers, two values. Seeds 0 to 2.
**Runs:** RCI, `tools/rci/sweeps/02_pool_v8_a13.sh`, 6 jobs.

- The runs repeat `00_pool_1v1` and `01_pool_steps` with one change: the pursuers fly `v8_a13`.
- `v8_a13` is the weak drone with its default values: a top motor speed of 5528 rpm and a drag value of 2.122. In level flight, its top speed is 8.0 m/s, and its top thrust to the side is 13.3 m/s².
- The evader flies the full drone. In level flight, its top speed is 32.7 m/s, and its top thrust to the side is 31.5 m/s².
- The reward is the team reward, `team_catch=true`: when one pursuer catches the evader, every pursuer gets the reward for the catch.
- A run has 1.4e9 steps. Half of them train the evader, so each side learns for 7e8 steps.

## Results

| config | pursuers | drone of the pursuers | seed | `caught_e` | `OOB_e` | `crash_e` | `coll_pp` | `time_limit` | `OOB_p` | win rate |
|---|---|---|---|---|---|---|---|---|---|---|
| `base` of `00_pool_1v1` | 1 | full | 0 | 0.186 | 0.566 | 0.019 | 0.000 | 0.214 | 0.012 | 0.771 |
| `base` of `00_pool_1v1` | 1 | full | 1 | 0.078 | 0.045 | 0.005 | 0.000 | 0.790 | 0.070 | 0.128 |
| `1v1` | 1 | `v8_a13` | 0 | 0.002 | 0.001 | 0.000 | 0.000 | 0.996 | 0.000 | 0.003 |
| `1v1` | 1 | `v8_a13` | 1 | 0.001 | 0.007 | 0.001 | 0.000 | 0.977 | 0.014 | 0.009 |
| `1v1` | 1 | `v8_a13` | 2 | 0.005 | 0.000 | 0.000 | 0.000 | 0.994 | 0.000 | 0.005 |
| `steps1.4e9` of `01_pool_steps` | 3 | full | 0 | 0.740 | 0.079 | 0.033 | 0.045 | 0.041 | 0.051 | 0.853 |
| `steps1.4e9` of `01_pool_steps` | 3 | full | 1 | 0.546 | 0.061 | 0.016 | 0.105 | 0.233 | 0.028 | 0.624 |
| `3v1` | 3 | `v8_a13` | 0 | 0.004 | 0.000 | 0.004 | 0.086 | 0.904 | 0.002 | 0.008 |
| `3v1` | 3 | `v8_a13` | 1 | 0.008 | 0.000 | 0.000 | 0.134 | 0.852 | 0.004 | 0.009 |
| `3v1` | 3 | `v8_a13` | 2 | 0.045 | 0.000 | 0.005 | 0.094 | 0.848 | 0.004 | 0.050 |
