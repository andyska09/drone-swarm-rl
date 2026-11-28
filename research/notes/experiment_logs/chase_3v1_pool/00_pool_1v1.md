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

| pursuer | evader | `caught_e` seed 0 | `caught_e` seed 1 | `crash_e` seed 0 | `crash_e` seed 1 | `OOB_e` seed 0 | `OOB_e` seed 1 |
|---|---|---|---|---|---|---|---|
| `pursuer_13` | `paths` | 0.999 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| `pursuer_13` | `evader_12` | 0.701 | 0.268 | 0.023 | 0.008 | 0.048 | 0.144 |
| `pursuer_13` | `evader_13` | 0.195 | 0.087 | 0.020 | 0.005 | 0.561 | 0.043 |
| `frpn` | `evader_13` | 0.001 | 0.001 | 0.004 | 0.025 | 0.145 | 0.169 |
