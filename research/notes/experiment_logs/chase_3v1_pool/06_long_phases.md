# 06_long_phases

**Question:** Do the last pursuers with the weak drone `v8_a13` win against the evader of the phase before, when a pool run has 4 long phases in place of 14 short ones, with and without the reset of the std?
**Setup:** `chase`, presets `1v1_v8_a13` and `3v1_v8_a13`, as a pool run: one pursuer or three pursuers with a weak drone of 8 m/s and one evader both learn, each side against the older versions of the other.
**Test:** The number of pursuers, two values, and `reset_std`, two values. Seeds 0 to 2.
**Runs:** RCI, 12 jobs. The first 6, with the reset:

```bash
python3 tools/rci/submit.py --walltime 2:15:00 --seeds 0 1 2 -- \
    --task chase --preset 1v1_v8_a13 --steps 2.8e9 \
    --set generations=3 \
    --set normalize_obs=false --set adaptive_lr=false \
    --set lr=1.25e-4 --set ent_coef=0.001 \
    --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
    --out runs/06_long_phases/1v1

python3 tools/rci/submit.py --walltime 2:15:00 --seeds 0 1 2 -- \
    --task chase --preset 3v1_v8_a13 --steps 2.8e9 \
    --set generations=3 \
    --set normalize_obs=false --set adaptive_lr=false \
    --set lr=1.25e-4 --set ent_coef=0.001 \
    --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
    --out runs/06_long_phases/3v1
```

The next 6, with no reset:

```bash
python3 tools/rci/submit.py --walltime 2:15:00 --seeds 0 1 2 -- \
    --task chase --preset 1v1_v8_a13 --steps 2.8e9 \
    --set generations=3 --set reset_std=false \
    --set normalize_obs=false --set adaptive_lr=false \
    --set lr=1.25e-4 --set ent_coef=0.001 \
    --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
    --out runs/06_long_phases/1v1_no_reset

python3 tools/rci/submit.py --walltime 2:15:00 --seeds 0 1 2 -- \
    --task chase --preset 3v1_v8_a13 --steps 2.8e9 \
    --set generations=3 --set reset_std=false \
    --set normalize_obs=false --set adaptive_lr=false \
    --set lr=1.25e-4 --set ent_coef=0.001 \
    --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
    --out runs/06_long_phases/3v1_no_reset
```

- The runs repeat `02_pool_v8_a13` with two changes: `generations=3` in place of 13, and 2.8e9 steps in place of 1.4e9.
- So each side learns for 3.5e8 steps in each phase, in place of 5e7.
- The `no_reset` runs have one more change: `reset_std=false`. Each side keeps the std from the end of its last phase.
- The pool is also smaller. In the last phase, the pursuers train against `paths` and three evaders, in place of `paths` and 13 evaders.
- The last pursuers are `pursuer_03`, and the evader of the phase before is `evader_02`. `pursuer_03` trains against `evader_02`, but never against `evader_03`.
- In `02_pool_v8_a13`, `pursuer_13` wins about 0.01 against `evader_12` in five of the six runs, and 0.32 in the sixth.

## Results

| config | pursuers | phases | `reset_std` | seed | `caught_e` | `OOB_e` | `crash_e` | `coll_pp` | `time_limit` | `OOB_p` | win rate | against the evader of the phase before | against `paths` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `1v1` of `02_pool_v8_a13` | 1 | 14 | true | 0 | 0.002 | 0.001 | 0.000 | 0.000 | 0.996 | 0.000 | 0.003 | 0.008 | 0.891 |
| `1v1` of `02_pool_v8_a13` | 1 | 14 | true | 1 | 0.001 | 0.007 | 0.001 | 0.000 | 0.977 | 0.014 | 0.009 | 0.013 | 0.863 |
| `1v1` of `02_pool_v8_a13` | 1 | 14 | true | 2 | 0.005 | 0.000 | 0.000 | 0.000 | 0.994 | 0.000 | 0.005 | 0.003 | 0.938 |
| `1v1` | 1 | 4 | true | 0 | 0.001 | 0.002 | 0.000 | 0.000 | 0.995 | 0.002 | 0.003 | 0.039 | 0.956 |
| `1v1` | 1 | 4 | true | 1 | 0.069 | 0.001 | 0.061 | 0.000 | 0.863 | 0.000 | 0.131 | 0.006 | 0.972 |
| `1v1` | 1 | 4 | true | 2 | 0.010 | 0.005 | 0.002 | 0.000 | 0.978 | 0.001 | 0.017 | 0.121 | 0.981 |
| `1v1_no_reset` | 1 | 4 | false | 0 | 0.003 | 0.001 | 0.034 | 0.000 | 0.961 | 0.000 | 0.038 | 0.159 | 0.987 |
| `1v1_no_reset` | 1 | 4 | false | 1 | 0.017 | 0.000 | 0.025 | 0.000 | 0.955 | 0.000 | 0.042 | 0.061 | 0.969 |
| `1v1_no_reset` | 1 | 4 | false | 2 | 0.036 | 0.001 | 0.050 | 0.000 | 0.904 | 0.001 | 0.087 | 0.082 | 0.988 |
| `3v1` of `02_pool_v8_a13` | 3 | 14 | true | 0 | 0.004 | 0.000 | 0.004 | 0.086 | 0.904 | 0.002 | 0.008 | 0.009 | 0.351 |
| `3v1` of `02_pool_v8_a13` | 3 | 14 | true | 1 | 0.008 | 0.000 | 0.000 | 0.134 | 0.852 | 0.004 | 0.009 | 0.014 | 0.190 |
| `3v1` of `02_pool_v8_a13` | 3 | 14 | true | 2 | 0.045 | 0.000 | 0.005 | 0.094 | 0.848 | 0.004 | 0.050 | 0.323 | 0.107 |
| `3v1` | 3 | 4 | true | 0 | 0.034 | 0.000 | 0.014 | 0.071 | 0.878 | 0.001 | 0.048 | 0.140 | 0.924 |
| `3v1` | 3 | 4 | true | 1 | 0.003 | 0.001 | 0.006 | 0.043 | 0.943 | 0.001 | 0.010 | 0.040 | 0.834 |
| `3v1` | 3 | 4 | true | 2 | 0.109 | 0.003 | 0.040 | 0.086 | 0.756 | 0.003 | 0.152 | 0.483 | 0.860 |
| `3v1_no_reset` | 3 | 4 | false | 0 | 0.054 | 0.000 | 0.007 | 0.028 | 0.894 | 0.001 | 0.061 | 0.472 | 0.944 |
| `3v1_no_reset` | 3 | 4 | false | 1 | 0.029 | 0.002 | 0.013 | 0.069 | 0.873 | 0.002 | 0.044 | 0.178 | 0.900 |
| `3v1_no_reset` | 3 | 4 | false | 2 | 0.038 | 0.000 | 0.004 | 0.108 | 0.835 | 0.001 | 0.042 | 0.045 | 0.865 |
