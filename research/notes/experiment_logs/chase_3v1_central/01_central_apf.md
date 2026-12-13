# 01_central_apf

**Question:** What catch (`caught_e`) do three pursuers give against the APF evader when one central policy flies them?
**Setup:** `chase`, preset `apf_3v1`: one central policy learns to fly three pursuers that catch one evader, and the APF pilot flies the evader.
**Test:** The central policy, one config. Seeds 0 and 1.
**Runs:** RCI, 2 jobs:

```bash
python3 tools/rci/submit.py --walltime 1:00:00 --seeds 0 1 -- \
    --task chase --preset apf_3v1 --steps 5e8 \
    --set central_policy=pursuer \
    --set normalize_obs=false --set adaptive_lr=false \
    --set lr=1.25e-4 --set ent_coef=0.001 \
    --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
    --out runs/01_central_apf/central
```

- The runs repeat `apf_3v1` of `11_ent_easy` with one change: the central policy.
- The decentralized policy of `11_ent_easy` catches 0.953. This is the number to compare with.
- Beside the catch, the result is `approx_kl_p` and `clipfrac_p` in training. They show if the learning rate fits the central policy.

## Results

| config | seeds | `caught_e` | min | max | `coll_pp` | `time_limit` | `time_to_catch` | `approx_kl_p`, last tenth of training | `clipfrac_p`, last tenth of training |
|---|---|---|---|---|---|---|---|---|---|
| `apf_3v1` of `11_ent_easy` | 2/2 | 0.953 | 0.949 | 0.958 | 0.045 | 0.000 | 2.580 | 0.0014 | 0.067 |
| `central` | 2/2 | 0.872 | 0.815 | 0.930 | 0.104 | 0.010 | 3.646 | 0.0043 | 0.253 |
