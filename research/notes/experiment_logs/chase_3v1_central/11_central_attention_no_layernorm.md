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

## Results

| policy | seed | `W` | win rate against its own last evader | `caught_e` against `paths` | `coll_pp` / `time_limit` against the strongest new evader |
|---|---|---|---|---|---|
| with LayerNorm, `steps1.4e9` of `10_central_attention_pool` | 0 | 0.056 | 0.475 | 0.888 | 0.341 / 0.551 |
| with LayerNorm, `steps1.4e9` of `10_central_attention_pool` | 1 | 0.050 | 0.819 | 0.927 | 0.117 / 0.045 |
| without LayerNorm, `no_layernorm` | 0 | 0.065 | 0.479 | 0.932 | 0.256 / 0.668 |
| without LayerNorm, `no_layernorm` | 1 | 0.057 | 0.340 | 0.890 | 0.081 / 0.590 |
