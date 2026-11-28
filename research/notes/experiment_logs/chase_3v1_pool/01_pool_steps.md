# 01_pool_steps

**Question:** How often do the last three pursuers catch the last evader in a 3v1 pool run?
**Setup:** `chase`, preset `3v1`, as a pool run: three pursuers and one evader both learn, each side against the older versions of the other.
**Test:** One config. Seeds 0 and 1.
**Runs:** RCI, `tools/rci/sweeps/01_pool_steps.sh`, 2 jobs.

## Results

| seed | `caught_e` | `death_rate_e` | evader lives |
|---|---|---|---|
| 0 | 0.740 | 0.113 | 0.147 |
| 1 | 0.546 | 0.078 | 0.375 |
