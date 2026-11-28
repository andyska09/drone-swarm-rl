# 01_pool_steps

**Question:** How often do the last three pursuers catch the last evader in a 3v1 pool run?
**Setup:** `chase`, preset `3v1`, as a pool run: three pursuers and one evader both learn, each side against the older versions of the other.
**Test:** One config. Seeds 0 and 1.
**Runs:** RCI, `tools/rci/sweeps/01_pool_steps.sh`, 2 jobs.

## Results

| pursuer | evader | `caught_e` seed 0 | `caught_e` seed 1 | `crash_e` seed 0 | `crash_e` seed 1 | `OOB_e` seed 0 | `OOB_e` seed 1 | `coll_pp` seed 0 | `coll_pp` seed 1 |
|---|---|---|---|---|---|---|---|---|---|
| `pursuer_13` | `paths` | 0.917 | 0.895 | 0.000 | 0.000 | 0.000 | 0.000 | 0.080 | 0.101 |
| `pursuer_13` | `evader_12` | 0.880 | 0.841 | 0.021 | 0.021 | 0.027 | 0.020 | 0.026 | 0.076 |
| `pursuer_13` | `evader_13` | 0.730 | 0.573 | 0.038 | 0.017 | 0.070 | 0.053 | 0.053 | 0.097 |
| `frpn` | `evader_13` | 0.023 | 0.039 | 0.009 | 0.017 | 0.001 | 0.003 | 0.643 | 0.572 |
