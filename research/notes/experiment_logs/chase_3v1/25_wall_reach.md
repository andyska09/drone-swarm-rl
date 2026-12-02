# 25_wall_reach

**Question:** When each wall pushes the APF evader from a shorter distance, what catch (`caught_e`) do one pursuer and three pursuers reach after they train against that evader?
**Setup:** `chase`, presets `apf_1v1_weak` and `apf_3v1_weak`: one pursuer or three pursuers with a weak drone of 4 m/s learn to catch one evader, and the APF pilot flies the evader.
**Test:** The reach of the wall push, three values, for three configs: one pursuer, three pursuers with the own reward, and three pursuers with the team reward. Seeds 0 and 1.
**Runs:** RCI, `tools/rci/sweeps/25_wall_reach.sh`, 18 jobs.

- The reach of the wall push is $r_{\text{wall}}$ of the APF pilot: a wall pushes the evader only when the evader is nearer to it than this distance. The env value is `apf_r_wall`. Without a change it is 9.997 m.
- A shorter reach also makes the push weaker at each distance from the wall, because the push grows with `1 / gap - 1 / r_wall`.
- The reach changes for all six walls at once: the four side walls, the floor and the ceiling.
- The own reward is `team_catch=false`: only the pursuer that catches the evader gets the reward for the catch. With the team reward, every pursuer gets it.
