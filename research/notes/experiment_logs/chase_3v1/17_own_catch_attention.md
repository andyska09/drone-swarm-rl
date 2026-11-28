# 17_own_catch_attention

**Question:** Does the attention net catch more (`caught_e`) than the MLP when only the pursuer that catches the evader gets the reward for the catch?
**Setup:** `chase`, preset `apf_3v1_weak`: three pursuers with a weak drone of 4 m/s learn to catch one evader, and the APF pilot flies the evader.
**Test:** The net, one config. Seeds 0 and 1.
**Runs:** RCI, 2 jobs:

```bash
python3 tools/rci/submit.py --walltime 2:00:00 --seeds 0 1 -- \
    --task chase --preset apf_3v1_weak --steps 5e8 \
    --set normalize_obs=false --set adaptive_lr=false \
    --set lr=1.25e-4 --set ent_coef=0.001 \
    --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
    --set net=attention \
    --set-env weak_max_rpm=4679 --set-env weak_air_resistance_coeff=4.244 \
    --set-env team_catch=false \
    --out runs/17_own_catch_attention/net_attention
```

## Results

| config | net | `team_catch` | `caught_e` | `time_limit` | `coll_pp` |
|---|---|---|---|---|---|
| `apf_3v1_weak_v4_a7` of `12_weak_pursuer` | MLP | true | 0.148 | 0.676 | 0.173 |
| `apf_3v1_weak_v4_a7` of `14_attention_presets` | attention | true | 0.105 | 0.806 | 0.089 |
| `team_catch_false` of `16_own_catch` | MLP | false | 0.663 | 0.099 | 0.238 |
| `net_attention` | attention | false | 0.457 | 0.371 | 0.171 |
