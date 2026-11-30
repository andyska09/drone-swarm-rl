# 21_team_catch_mlp_long

**Question:** With 1e9 steps, what catch (`caught_e`) does the MLP reach when every pursuer gets the reward for the catch?
**Setup:** `chase`, preset `apf_3v1_weak`: three pursuers with a weak drone of 4 m/s learn to catch one evader, and the APF pilot flies the evader.
**Test:** The steps, one config. Seeds 0 and 1.
**Runs:** RCI, 2 jobs:

```bash
python3 tools/rci/submit.py --walltime 1:00:00 --seeds 0 1 -- \
    --task chase --preset apf_3v1_weak --steps 1e9 \
    --set normalize_obs=false --set adaptive_lr=false \
    --set lr=1.25e-4 --set ent_coef=0.001 \
    --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
    --set-env weak_max_rpm=4679 --set-env weak_air_resistance_coeff=4.244 \
    --out runs/21_team_catch_mlp_long/steps1e9
```

## Results

| config | `team_catch` | steps | `caught_e` | `time_limit` | `coll_pp` | `time_to_catch` |
|---|---|---|---|---|---|---|
| `apf_3v1_weak_v4_a7` of `12_weak_pursuer` | true | 5e8 | 0.148 | 0.676 | 0.173 | 6.669 |
| `steps1e9` of `20_own_catch_mlp_long` | false | 1e9 | 0.887 | 0.030 | 0.083 | 5.335 |
| `steps1e9` | true | 1e9 | 0.411 | 0.496 | 0.091 | 6.900 |
