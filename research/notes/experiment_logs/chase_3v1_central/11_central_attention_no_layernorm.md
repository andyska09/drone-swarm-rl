# 11_central_attention_no_layernorm

**Question:** Does the central policy with attention reach a higher worst-case win rate `W` without the LayerNorm after its embedding?
**Setup:** `chase`, preset `3v1`, as a pool run: one central policy that flies three pursuers and one evader both learn, each side against the older versions of the other.
**Test:** One config, with the score after the run. Seeds 0 and 1.
**Runs:** RCI, 2 jobs:

```bash
python3 tools/rci/submit.py --walltime 2:59:00 --score --seeds 0 1 -- \
    --task chase --preset 3v1 --steps 1.4e9 \
    --set generations=13 \
    --set central_policy=pursuer --set central_layernorm=false \
    --set normalize_obs=false --set adaptive_lr=false \
    --set lr=1.25e-4 --set ent_coef=0.001 \
    --set gamma=0.995 --set clip_eps=0.1 --set num_steps=128 \
    --out runs/11_central_attention_no_layernorm/no_layernorm
```

- The run repeats `steps1.4e9` of `10_central_attention_pool` with one change, `central_layernorm=false`. 
