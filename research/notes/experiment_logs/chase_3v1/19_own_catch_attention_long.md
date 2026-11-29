# 19_own_catch_attention_long

**Question:** With 1e9 steps, what catch (`caught_e`) does the attention net reach when only the pursuer that catches the evader gets the reward for the catch?
**Setup:** `chase`, preset `apf_3v1_weak`: three pursuers with a weak drone of 4 m/s learn to catch one evader, and the APF pilot flies the evader.
**Test:** The steps, one config. Seeds 0 and 1.
**Runs:** RCI, 2 jobs:

```bash
python3 tools/rci/submit.py --walltime 3:00:00 --seeds 0 1 -- \
    --task chase --preset apf_3v1_weak --steps 1e9 \
    --set normalize_obs=false --set adaptive_lr=false \
    --set lr=1.25e-4 --set ent_coef=0.001 \
    --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
    --set net=attention \
    --set-env weak_max_rpm=4679 --set-env weak_air_resistance_coeff=4.244 \
    --set-env team_catch=false \
    --out runs/19_own_catch_attention_long/steps1e9
```

## Results

| config | net | steps | `caught_e` | `time_limit` | `coll_pp` |
|---|---|---|---|---|---|
| `team_catch_false` of `16_own_catch` | MLP | 5e8 | 0.663 | 0.099 | 0.238 |
| `net_attention` of `17_own_catch_attention` | attention | 5e8 | 0.457 | 0.371 | 0.171 |
| `steps1e9` | attention | 1e9 | 0.754 | 0.170 | 0.075 |
