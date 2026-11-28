# 00_pool_1v1

**Question:** How often does the last pursuer catch the last evader in a 1v1 pool run with the new `lr`, `ent_coef` and `gamma`?
**Setup:** `chase`, preset `default`, as a pool run: one pursuer and one evader both learn, each side against the older versions of the other.
**Test:** One config. Seeds 0 and 1.
**Runs:** RCI, 2 jobs:

```bash
python3 tools/rci/submit.py --walltime 1:00:00 --seeds 0 1 -- \
    --task chase --preset default --steps 1.4e9 \
    --set generations=13 \
    --set normalize_obs=false --set adaptive_lr=false \
    --set lr=1.25e-4 --set ent_coef=0.001 \
    --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
    --out runs/00_pool_1v1/base
```

## Results

| seed | `caught_e` | `death_rate_e` | evader lives |
|---|---|---|---|
| 0 | 0.186 | 0.584 | 0.229 |
| 1 | 0.078 | 0.051 | 0.871 |
