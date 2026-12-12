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
