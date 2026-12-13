# 02_frozen_evader

**Question:** How high do new pursuers with the weak drone `v8_a13` bring their win rate against the last evader of a pool run, when they train against it alone?
**Setup:** `chase`, preset `3v1_v8_a13`: three pursuers with a weak drone of 8 m/s learn to catch one evader of a finished pool run, and the evader does not learn.
**Test:** The seed of the pool run of the evader, three values. Seeds 0 to 2 for the pursuers.
**Runs:** RCI, `tools/rci/sweeps/02_frozen_evader.sh`, 9 jobs.

- The evader is `evader_13` of `02_pool_v8_a13`, config `3v1`.
- Each team of pursuers starts from random weights and trains for 1e9 steps.
- The result of an evader is the highest win rate over its three teams.
