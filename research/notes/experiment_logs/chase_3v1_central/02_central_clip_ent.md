# 02_central_clip_ent

**Question:** Which `clip_eps` and `ent_coef` give the central policy the highest catch (`caught_e`) against the APF evader?
**Setup:** `chase`, preset `apf_3v1`: one central policy learns to fly three pursuers that catch one evader, and the APF pilot flies the evader.
**Test:** `clip_eps` and `ent_coef`, two values each. Seeds 0 and 1.
**Runs:** RCI, `tools/rci/sweeps/02_central_clip_ent.sh`, 6 jobs.

- The config with `clip_eps` 0.1 and `ent_coef` 0.001 does not run again: its row is `central` of `01_central_apf`.
- In `01_central_apf`, PPO cuts the step for 0.253 of the samples, and the std of the actions stays near 1.0.
- Beside the catch, the result is `clipfrac_p` in training and the std of the actions at the end of the run.

## Results

| config | `clip_eps` | `ent_coef` | seeds | `caught_e` | min | max | `coll_pp` | `time_limit` | `time_to_catch` | `clipfrac_p`, last tenth of training | std at the end, mean of the action values |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `apf_3v1` of `11_ent_easy`, decentralized | 0.1 | 0.001 | 2/2 | 0.953 | 0.949 | 0.958 | 0.045 | 0.000 | 2.580 | 0.067 | 0.462 |
| `central` of `01_central_apf` | 0.1 | 0.001 | 2/2 | 0.872 | 0.815 | 0.930 | 0.104 | 0.010 | 3.646 | 0.253 | 0.924 |
| `clip0.2` | 0.2 | 0.001 | 2/2 | 0.915 | 0.912 | 0.919 | 0.063 | 0.002 | 3.354 | 0.247 | 0.543 |
| `ent0.0003` | 0.1 | 0.0003 | 2/2 | 0.952 | 0.942 | 0.962 | 0.036 | 0.000 | 3.263 | 0.280 | 0.679 |
| `clip0.2_ent0.0003` | 0.2 | 0.0003 | 2/2 | 0.819 | 0.714 | 0.923 | 0.131 | 0.024 | 3.942 | 0.281 | 0.378 |
