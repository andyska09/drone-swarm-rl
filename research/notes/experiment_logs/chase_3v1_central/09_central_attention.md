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
