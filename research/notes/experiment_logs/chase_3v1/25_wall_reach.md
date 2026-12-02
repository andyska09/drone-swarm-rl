# 25_wall_reach

**Question:** When each wall pushes the APF evader from a shorter distance, what catch (`caught_e`) do one pursuer and three pursuers reach after they train against that evader?
**Setup:** `chase`, presets `apf_1v1_weak` and `apf_3v1_weak`: one pursuer or three pursuers with a weak drone of 4 m/s learn to catch one evader, and the APF pilot flies the evader.
**Test:** The reach of the wall push, three values, for three configs: one pursuer, three pursuers with the own reward, and three pursuers with the team reward. Seeds 0 and 1.
**Runs:** RCI, `tools/rci/sweeps/25_wall_reach.sh`, 18 jobs.

- The reach of the wall push is $r_{\text{wall}}$ of the APF pilot: a wall pushes the evader only when the evader is nearer to it than this distance. The env value is `apf_r_wall`. Without a change it is 9.997 m.
- A shorter reach also makes the push weaker at each distance from the wall, because the push grows with `1 / gap - 1 / r_wall`.
- The reach changes for all six walls at once: the four side walls, the floor and the ceiling.
- The own reward is `team_catch=false`: only the pursuer that catches the evader gets the reward for the catch. With the team reward, every pursuer gets it.

## Results

| config | pursuers | `team_catch` | `apf_r_wall` | `caught_e` | min | max | `time_limit` | `coll_pp` | `time_to_catch` |
|---|---|---|---|---|---|---|---|---|---|
| `steps1e9` of `22_one_pursuer_long` | 1 | true | 9.997 m | 0.859 | 0.831 | 0.887 | 0.141 | 0.000 | 6.489 |
| `one_r_wall7.5` | 1 | true | 7.5 m | 0.504 | 0.278 | 0.729 | 0.496 | 0.000 | 7.025 |
| `one_r_wall5` | 1 | true | 5 m | 0.385 | 0.271 | 0.499 | 0.613 | 0.000 | 7.031 |
| `one_r_wall2.5` | 1 | true | 2.5 m | 0.154 | 0.027 | 0.282 | 0.838 | 0.000 | 6.671 |
| `steps1e9` of `20_own_catch_mlp_long` | 3 | false | 9.997 m | 0.887 | 0.884 | 0.890 | 0.030 | 0.083 | 5.335 |
| `own_r_wall7.5` | 3 | false | 7.5 m | 0.617 | 0.491 | 0.743 | 0.268 | 0.114 | 6.409 |
| `own_r_wall5` | 3 | false | 5 m | 0.232 | 0.192 | 0.272 | 0.661 | 0.106 | 6.119 |
| `own_r_wall2.5` | 3 | false | 2.5 m | 0.099 | 0.085 | 0.112 | 0.847 | 0.052 | 5.402 |
| `steps1e9` of `21_team_catch_mlp_long` | 3 | true | 9.997 m | 0.411 | 0.385 | 0.438 | 0.496 | 0.091 | 6.900 |
| `team_r_wall7.5` | 3 | true | 7.5 m | 0.114 | 0.096 | 0.131 | 0.816 | 0.067 | 6.721 |
| `team_r_wall5` | 3 | true | 5 m | 0.046 | 0.040 | 0.053 | 0.900 | 0.045 | 5.865 |
| `team_r_wall2.5` | 3 | true | 2.5 m | 0.037 | 0.034 | 0.040 | 0.885 | 0.050 | 5.772 |
