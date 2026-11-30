# 22_one_pursuer_long

**Question:** With 1e9 steps, what catch (`caught_e`) does one pursuer reach?
**Setup:** `chase`, preset `apf_1v1_weak`: one pursuer with a weak drone of 4 m/s learns to catch one evader, and the APF pilot flies the evader.
**Test:** The steps, one config. Seeds 0 and 1.
**Runs:** RCI, 2 jobs:

```bash
python3 tools/rci/submit.py --walltime 1:00:00 --seeds 0 1 -- \
    --task chase --preset apf_1v1_weak --steps 1e9 \
    --set normalize_obs=false --set adaptive_lr=false \
    --set lr=1.25e-4 --set ent_coef=0.001 \
    --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
    --set-env weak_max_rpm=4679 --set-env weak_air_resistance_coeff=4.244 \
    --out runs/22_one_pursuer_long/steps1e9
```

## Results

| config | pursuers | steps | `caught_e` | `time_limit` | `coll_pp` | `time_to_catch` |
|---|---|---|---|---|---|---|
| `apf_1v1_weak_v4_a7` of `12_weak_pursuer` | 1 | 5e8 | 0.702 | 0.298 | 0.000 | 6.791 |
| `steps1e9` of `20_own_catch_mlp_long` | 3 | 1e9 | 0.887 | 0.030 | 0.083 | 5.335 |
| `steps1e9` | 1 | 1e9 | 0.859 | 0.141 | 0.000 | 6.489 |
