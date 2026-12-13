# 02_central_clip_ent

**Question:** Which `clip_eps` and `ent_coef` give the central policy the highest catch (`caught_e`) against the APF evader?
**Setup:** `chase`, preset `apf_3v1`: one central policy learns to fly three pursuers that catch one evader, and the APF pilot flies the evader.
**Test:** `clip_eps` and `ent_coef`, two values each. Seeds 0 and 1.
**Runs:** RCI, `tools/rci/sweeps/02_central_clip_ent.sh`, 6 jobs.

- The config with `clip_eps` 0.1 and `ent_coef` 0.001 does not run again: its row is `central` of `01_central_apf`.
- In `01_central_apf`, PPO cuts the step for 0.253 of the samples, and the std of the actions stays near 1.0.
- Beside the catch, the result is `clipfrac_p` in training and the std of the actions at the end of the run.
