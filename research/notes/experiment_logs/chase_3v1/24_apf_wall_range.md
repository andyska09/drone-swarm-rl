# 24_apf_wall_range

**Question:** When the walls push the APF evader from a shorter distance, what catch (`caught_e`) do the trained pursuers reach?
**Setup:** `chase`, presets `apf_1v1_weak` and `apf_3v1_weak`: pursuers with a weak drone of 4 m/s, which learned against the APF pilot, fly against an APF pilot with a smaller $r_{\text{wall}}$, and nobody learns.
**Test:** $r_{\text{wall}}$ of the APF pilot, four values, for three trained policies. Seeds 0 and 1 of each policy, 1024 episodes each.
**Runs:** local:

```bash
python scratch/analysis_20/e1_room.py ONE10 OWN10 TEAM10
```

- $r_{\text{wall}}$ is the gap under which a wall pushes the evader. With 9.997 m, only the middle 12 x 12 m of the arena of 32 x 32 m has no push from a side wall.

## Results

| metric | $r_{\text{wall}}$ | one pursuer, `steps1e9` of `22_one_pursuer_long` | three pursuers, `team_catch=false`, `steps1e9` of `20_own_catch_mlp_long` | three pursuers, `team_catch=true`, `steps1e9` of `21_team_catch_mlp_long` |
|---|---|---|---|---|
| `caught_e` | 9.997 m, the APF pilot of training | 0.870 | 0.887 | 0.409 |
| `caught_e` | 7.5 m | 0.360 | 0.569 | 0.228 |
| `caught_e` | 5 m | 0.135 | 0.282 | 0.127 |
| `caught_e` | 2.5 m | 0.051 | 0.135 | 0.077 |
| | | | | |
| `time_limit` | 9.997 m, the APF pilot of training | 0.130 | 0.029 | 0.496 |
| `time_limit` | 7.5 m | 0.640 | 0.215 | 0.663 |
| `time_limit` | 5 m | 0.865 | 0.356 | 0.723 |
| `time_limit` | 2.5 m | 0.935 | 0.508 | 0.720 |
| | | | | |
| `coll_pp` | 9.997 m, the APF pilot of training | 0.000 | 0.084 | 0.093 |
| `coll_pp` | 7.5 m | 0.000 | 0.214 | 0.106 |
| `coll_pp` | 5 m | 0.000 | 0.361 | 0.145 |
| `coll_pp` | 2.5 m | 0.000 | 0.343 | 0.175 |
