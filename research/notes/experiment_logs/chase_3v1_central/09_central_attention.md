# 09_central_attention

**Question:** What catch (`caught_e`) and what `coll_pp` do three pursuers reach against the APF evader, when the central policy with attention flies them?
**Setup:** `chase`, preset `apf_3v1`: one central policy learns to fly three pursuers that catch one evader, and the APF pilot flies the evader.
**Test:** The central policy with attention, one config. Seeds 0 and 1.
**Runs:** RCI, 2 jobs:

```bash
python3 tools/rci/submit.py --walltime 1:00:00 --seeds 0 1 -- \
    --task chase --preset apf_3v1 --steps 5e8 \
    --set central_policy=pursuer \
    --set normalize_obs=false --set adaptive_lr=false \
    --set lr=1.25e-4 --set ent_coef=0.001 \
    --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
    --out runs/09_central_attention/attention
```

- Beside the catch and `coll_pp`, the result is `approx_kl_p` and `clipfrac_p` in the last tenth of training, and the catch in training at 1e8, 2e8 and 3e8 steps. They show if the learning rate fits the network, and how fast it learns.

## Results

| policy | seed | `caught_e` | `coll_pp` | `time_limit` | `time_to_catch` | `approx_kl_p`, last tenth of training | `clipfrac_p`, last tenth of training | `caught_e` in training, mean of the 1e7 steps before 1e8 / 2e8 / 3e8 steps |
|---|---|---|---|---|---|---|---|---|
| decentralized, `apf_3v1` of `11_ent_easy` | 0 | 0.958 | 0.042 | 0.000 | 2.555 | 0.0014 | 0.067 | 0.59 / 0.88 / 0.94 |
| decentralized, `apf_3v1` of `11_ent_easy` | 1 | 0.949 | 0.048 | 0.000 | 2.606 | 0.0014 | 0.066 | 0.59 / 0.85 / 0.91 |
| central MLP, `apf` of `06_central_own_advantage` | 0 | 0.860 | 0.091 | 0.032 | 4.388 | 0.0032 | 0.176 | 0.27 / 0.44 / 0.65 |
| central MLP, `apf` of `06_central_own_advantage` | 1 | 0.932 | 0.064 | 0.000 | 3.081 | 0.0031 | 0.171 | 0.36 / 0.70 / 0.83 |
| central attention, `attention` | 0 | 0.901 | 0.095 | 0.000 | 2.833 | 0.0017 | 0.086 | 0.28 / 0.59 / 0.78 |
| central attention, `attention` | 1 | 0.935 | 0.064 | 0.000 | 2.643 | 0.0019 | 0.094 | 0.33 / 0.63 / 0.84 |
