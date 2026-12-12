# 01_frozen_last

**Question:** How low does a new evader bring the win rate of the last pursuers of a pool run, when it trains against them alone?
**Setup:** `chase`, presets `default` and `3v1`: one evader learns to escape from one pursuer or three pursuers of a finished pool run, and the pursuers do not learn.
**Test:** The pursuer side, two kinds. The seed of its pool run, two values. Seeds 0 to 2 for the evader.
**Runs:** RCI, `tools/rci/sweeps/01_frozen_last.sh`, 12 jobs.

- The pursuers are `pursuer_13` of `00_pool_1v1` and of `01_pool_steps`.
- Each evader starts from random weights and trains for 5e8 steps.
- The result of a pursuer side is its lowest win rate over its three evaders.
