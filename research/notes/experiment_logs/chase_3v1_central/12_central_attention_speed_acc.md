# 12_central_attention_speed_acc

**Question:** At which top speed and top thrust to the side of the pursuers does the win rate of the central policy with attention fall, in a 3v1 pool run?
**Setup:** `chase`, preset `3v1_v8_a13`, as a pool run: one central policy that flies three pursuers with a weak drone and one evader with the full drone both learn, each side against the older versions of the other.
**Test:** The top speed of the pursuers, two values, and their top thrust to the side, three values. Seeds 0 and 1.
**Runs:** RCI, `tools/rci/sweeps/12_central_attention_speed_acc.sh`, 12 jobs.

- Each run is `no_layernorm` of `11_central_attention_no_layernorm` with a weaker drone for the pursuers, and with no score.
- The evader flies the full drone in every run: a top speed of 32.7 m/s and a top thrust to the side of 31.5 m/s².

## Results

| pursuers | top speed | top thrust to the side | seed | win rate against its own last evader | `caught_e` against `paths` | `coll_pp` / `time_limit` against its own last evader |
|---|---|---|---|---|---|---|
| `v16_a13` | 16 m/s | 13.3 m/s² | 0 | 0.034 | 0.270 | 0.392 / 0.548 |
| `v16_a13` | 16 m/s | 13.3 m/s² | 1 | 0.018 | 0.172 | 0.214 / 0.692 |
| `v24_a13` | 24 m/s | 13.3 m/s² | 0 | 0.016 | 0.304 | 0.200 / 0.770 |
| `v24_a13` | 24 m/s | 13.3 m/s² | 1 | 0.019 | 0.243 | 0.242 / 0.678 |
| `v16_a20` | 16 m/s | 20 m/s² | 0 | 0.489 | 0.832 | 0.291 / 0.215 |
| `v16_a20` | 16 m/s | 20 m/s² | 1 | 0.448 | 0.684 | 0.161 / 0.384 |
| `v24_a20` | 24 m/s | 20 m/s² | 0 | 0.217 | 0.805 | 0.078 / 0.653 |
| `v24_a20` | 24 m/s | 20 m/s² | 1 | 0.316 | 0.778 | 0.266 / 0.346 |
| `v16_a31` | 16 m/s | 31.5 m/s² | 0 | 0.359 | 0.858 | 0.284 / 0.304 |
| `v16_a31` | 16 m/s | 31.5 m/s² | 1 | 0.667 | 0.950 | 0.169 / 0.096 |
| `v24_a31` | 24 m/s | 31.5 m/s² | 0 | 0.703 | 0.965 | 0.160 / 0.056 |
| `v24_a31` | 24 m/s | 31.5 m/s² | 1 | 0.421 | 0.848 | 0.105 / 0.435 |
| full drone, `no_layernorm` of `11_central_attention_no_layernorm` | 32.7 m/s | 31.5 m/s² | 0 | 0.479 | 0.932 | 0.120 / 0.280 |
| full drone, `no_layernorm` of `11_central_attention_no_layernorm` | 32.7 m/s | 31.5 m/s² | 1 | 0.340 | 0.890 | 0.130 / 0.445 |
