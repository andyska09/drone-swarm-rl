# 04_long_phase_0

**Question:** How high is the win rate of the last pursuers against the last evader in a 3v1 pool run with the weak drone `v8_a13`, when phase 0 has ten times more steps?
**Setup:** `chase`, preset `3v1_v8_a13`, as a pool run: three pursuers with a weak drone of 8 m/s and one evader both learn, each side against the older versions of the other.
**Test:** The std reset at the start of each phase, two values. Seeds 0 to 2.
**Runs:** RCI, `tools/rci/sweeps/04_long_phase_0.sh`, 6 jobs.

- `reset` repeats config `3v1` of `02_pool_v8_a13` with one change: phase 0 has 5e8 steps for each side, in place of 5e7.
- In phase 0, the pursuers train against `paths`, and the evader trains against FRPN.
- Phases 1 to 13 keep 5e7 steps for each side. So a run has 2.3e9 steps.
- `no_reset` is `reset` with `reset_std=false`: each side keeps the std from the end of its last phase.
- After 5e8 steps against the APF evader, the std of three weak pursuers is about 0.45, in `13_weak_pursuer_long`. With the reset, a phase of 5e7 steps brings the std from 1.0 to about 0.83.
