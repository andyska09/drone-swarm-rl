# 23_own_catch_no_contact

**Question:** With no contact between the pursuers, what catch (`caught_e`) do three pursuers reach when only the pursuer that catches the evader gets the reward for the catch?
**Setup:** `chase`, preset `apf_3v1_weak`: three pursuers with a weak drone of 4 m/s learn to catch one evader, and the APF pilot flies the evader.
**Test:** The contact between two drones, one config. Seeds 0 and 1.
**Runs:** RCI, 2 jobs:

```bash
python3 tools/rci/submit.py --walltime 1:00:00 --seeds 0 1 -- \
    --task chase --preset apf_3v1_weak --steps 1e9 \
    --set normalize_obs=false --set adaptive_lr=false \
    --set lr=1.25e-4 --set ent_coef=0.001 \
    --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
    --set-env weak_max_rpm=4679 --set-env weak_air_resistance_coeff=4.244 \
    --set-env team_catch=false \
    --set-env net_kills=false --set-env collision_dist=0 \
    --out runs/23_own_catch_no_contact/no_contact
```

- `net_kills=false`: a pursuer in the net of a different pursuer is not a collision.
- `collision_dist=0`: no two bodies collide. This holds for two pursuers, and for a pursuer and the evader, so the cost `coll_pe` goes away too.
- A capture with the net stays.

## Results

| config | contact | steps | `caught_e` | min | max | `time_limit` | `coll_pp` | `time_to_catch` |
|---|---|---|---|---|---|---|---|---|
| `steps1e9` of `20_own_catch_mlp_long` | yes | 1e9 | 0.887 | 0.884 | 0.890 | 0.030 | 0.083 | 5.335 |
| `no_contact` | no | 1e9 | 0.895 | 0.831 | 0.959 | 0.105 | 0.000 | 5.374 |
