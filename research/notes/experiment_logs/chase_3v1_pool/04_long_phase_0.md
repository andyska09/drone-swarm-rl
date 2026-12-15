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

## Results

| config | steps of phase 0, each side | `reset_std` | seed | `caught_e` | `OOB_e` | `crash_e` | `coll_pp` | `time_limit` | `OOB_p` | win rate | `pursuer_00` against `paths` | `pursuer_00` against APF |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `3v1` of `02_pool_v8_a13` | 5e7 | true | 0 | 0.004 | 0.000 | 0.004 | 0.086 | 0.904 | 0.002 | 0.008 | 0.008 | 0.011 |
| `3v1` of `02_pool_v8_a13` | 5e7 | true | 1 | 0.008 | 0.000 | 0.000 | 0.134 | 0.852 | 0.004 | 0.009 | 0.024 | 0.021 |
| `3v1` of `02_pool_v8_a13` | 5e7 | true | 2 | 0.045 | 0.000 | 0.005 | 0.094 | 0.848 | 0.004 | 0.050 | 0.015 | 0.010 |
| `reset` | 5e8 | true | 0 | 0.010 | 0.001 | 0.006 | 0.064 | 0.918 | 0.001 | 0.017 | 0.901 | 0.823 |
| `reset` | 5e8 | true | 1 | 0.022 | 0.002 | 0.006 | 0.058 | 0.913 | 0.000 | 0.029 | 0.928 | 0.888 |
| `reset` | 5e8 | true | 2 | 0.019 | 0.000 | 0.006 | 0.066 | 0.905 | 0.002 | 0.025 | 0.935 | 0.874 |
| `no_reset` | 5e8 | false | 0 | 0.067 | 0.001 | 0.023 | 0.076 | 0.818 | 0.003 | 0.090 | 0.907 | 0.860 |
| `no_reset` | 5e8 | false | 1 | 0.069 | 0.002 | 0.020 | 0.033 | 0.836 | 0.021 | 0.090 | 0.892 | 0.885 |
| `no_reset` | 5e8 | false | 2 | 0.044 | 0.000 | 0.002 | 0.081 | 0.853 | 0.002 | 0.047 | 0.940 | 0.878 |
