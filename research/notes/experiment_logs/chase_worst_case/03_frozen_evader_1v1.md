# 03_frozen_evader_1v1

**Question:** How high does one new pursuer with the weak drone `v8_a13` bring its win rate against the last evader of a 1v1 pool run, when it trains against it alone?
**Setup:** `chase`, preset `1v1_v8_a13`: one pursuer with a weak drone of 8 m/s learns to catch one evader of a finished pool run, and the evader does not learn.
**Test:** The seed of the pool run of the evader, three values. Seeds 0 to 2 for the pursuer.
**Runs:** RCI, `tools/rci/sweeps/03_frozen_evader_1v1.sh`, 9 jobs.

- The runs repeat `02_frozen_evader` with one change: one pursuer in place of three.
- The evader is `evader_13` of `02_pool_v8_a13`, config `1v1`.
- Each pursuer starts from random weights and trains for 1e9 steps.
- The result of an evader is the highest win rate over its three pursuers.
