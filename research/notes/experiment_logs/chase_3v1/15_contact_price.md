# 15_contact_price

**Question:** Do three weak pursuers catch more (`caught_e`) when a collision between two pursuers costs them less?
**Setup:** `chase`, preset `apf_3v1_weak`: three pursuers with a weak drone of 4 m/s learn to catch one evader, and the APF pilot flies the evader.
**Test:** What a collision between two pursuers costs, three configs. Seeds 0 and 1.
**Runs:** RCI, `tools/rci/sweeps/15_contact_price.sh`, 6 jobs.

## Results

| config | `caught_e` | `time_limit` | `coll_pp` |
|---|---|---|---|
| `apf_3v1_weak_v4_a7` of `12_weak_pursuer` | 0.148 | 0.676 | 0.173 |
| `coll_pp0` | 0.050 | 0.056 | 0.894 |
| `net_kills_false` | 0.176 | 0.676 | 0.148 |
| `no_contact` | 0.183 | 0.815 | 0.000 |
