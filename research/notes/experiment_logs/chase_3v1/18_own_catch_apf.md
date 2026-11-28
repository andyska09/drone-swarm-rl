# 18_own_catch_apf

**Question:** How do three pursuers with the base drone fly and catch (`caught_e`) when only the pursuer that catches the evader gets the reward for the catch?
**Setup:** `chase`, preset `apf_3v1`: three pursuers learn to catch one evader, and the APF pilot flies the evader.
**Test:** Who gets the reward for a catch, one config. Seeds 0 and 1.
**Runs:** RCI, 2 jobs:

```bash
python3 tools/rci/submit.py --walltime 1:00:00 --seeds 0 1 -- \
    --task chase --preset apf_3v1 --steps 5e8 \
    --set normalize_obs=false --set adaptive_lr=false \
    --set lr=1.25e-4 --set ent_coef=0.001 \
    --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
    --set-env team_catch=false \
    --out runs/18_own_catch_apf/team_catch_false
```

## Results

| config | `caught_e` | `time_limit` | `coll_pp` | `time_to_catch` |
|---|---|---|---|---|
| `apf_3v1` of `11_ent_easy` | 0.953 | 0.000 | 0.045 | 2.580 |
| `team_catch_false` | 0.889 | 0.000 | 0.111 | 1.592 |
