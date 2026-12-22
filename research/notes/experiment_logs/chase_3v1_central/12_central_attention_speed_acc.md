# 12_central_attention_speed_acc

**Question:** At which top speed and top thrust to the side of the pursuers does the win rate of the central policy with attention fall, in a 3v1 pool run?
**Setup:** `chase`, preset `3v1_v8_a13`, as a pool run: one central policy that flies three pursuers with a weak drone and one evader with the full drone both learn, each side against the older versions of the other.
**Test:** The top speed of the pursuers, two values, and their top thrust to the side, three values. Seeds 0 and 1.
**Runs:** RCI, `tools/rci/sweeps/12_central_attention_speed_acc.sh`, 12 jobs.

- Each run is `no_layernorm` of `11_central_attention_no_layernorm` with a weaker drone for the pursuers, and with no score.
