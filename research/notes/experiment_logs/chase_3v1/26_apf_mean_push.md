# 26_apf_mean_push

**Question:** When the APF evader takes the mean push, at which reach of the wall push do three pursuers catch 0.80 or more (`caught_e`) while one pursuer catches 0.50 or less?
**Setup:** `chase`, presets `apf_1v1_weak` and `apf_3v1_weak`: one pursuer or three pursuers with a weak drone of 4 m/s learn to catch one evader, and the APF pilot flies the evader.
**Test:** The reach of the wall push, three values, for two configs: one pursuer, and three pursuers with the own reward. Every run has the mean push. Seeds 2 to 6.
**Runs:** RCI, `tools/rci/sweeps/26_apf_mean_push.sh`, 30 jobs.

- The mean push: the APF evader adds the pushes from the pursuers and divides the sum by the number of pursuers. The env value is `apf_mean_push=true`. Without it, the evader takes the sum.
- With three pursuers, the push from each pursuer is then one third. With one pursuer, nothing changes.
- The reach of the wall push is $r_{\text{wall}}$ of the APF pilot: a wall pushes the evader only when the evader is nearer to it than this distance. The env value is `apf_r_wall`. Without a change it is 9.997 m.
- The own reward is `team_catch=false`: only the pursuer that catches the evader gets the reward for the catch.
- The claim has three parts. All three must hold at the same reach:
  1. Three pursuers catch 0.80 or more.
  2. One pursuer catches 0.50 or less.
  3. Three pursuers catch more than the control group.
- The control group is three copies of the one-pursuer policy of the same reach and seed. They fly in the game of three pursuers. Each copy sees only the evader, and no two drones collide (`net_kills=false`, `collision_dist=0`). The control group does not train. It flies on the Mac after the runs.
- The control group shows what three pursuers gain with no teamwork: three tries, against an evader with one third of the push.
- Each number is `caught_e` of the eval of 4096 episodes: the mean over the 5 seeds, with a 95 % bootstrap interval over the seeds. For this interval, draw 5 of the 5 seeds with repeats, many times. The interval holds the middle 95 % of the means.
- A part holds when its whole interval is on the right side of its line. For part 3, the interval is that of the difference between three pursuers and the control group, and its line is 0.
- The prediction, written before the runs, is `caught_e` at 7.5, 5 and 2.5 m. One pursuer: 0.50, 0.40 and 0.15. Three pursuers: 0.90, 0.80 and 0.65. The control group: 0.78, 0.70 and 0.45. So the claim can hold only at 5 m, and part 3 is the least sure part.
- The reason for the prediction: the policies of seeds 0 and 1 of `25_wall_reach` flew 1024 episodes each against the mean push, with no new training (`scratch/apf_claim/s6_feel.py`). At 5 m, one pursuer caught 0.388, three pursuers 0.505, and the control group 0.707.

## Results

| config | pursuers | rule | `apf_r_wall` | `caught_e` | 95 % interval | min | max | `time_limit` | `coll_pp` |
|---|---|---|---|---|---|---|---|---|---|
| `one_r_wall7.5` | 1 | mean | 7.5 m | 0.536 | 0.469 to 0.605 | 0.455 | 0.652 | 0.463 | 0.000 |
| `one_r_wall5` | 1 | mean | 5 m | 0.102 | 0.038 to 0.199 | 0.019 | 0.292 | 0.895 | 0.000 |
| `one_r_wall2.5` | 1 | mean | 2.5 m | 0.101 | 0.047 to 0.190 | 0.042 | 0.273 | 0.889 | 0.000 |
| `own_r_wall7.5` | 3 | mean | 7.5 m | 0.786 | 0.761 to 0.813 | 0.755 | 0.831 | 0.115 | 0.098 |
| `own_r_wall5` | 3 | mean | 5 m | 0.825 | 0.802 to 0.854 | 0.789 | 0.878 | 0.087 | 0.086 |
| `own_r_wall2.5` | 3 | mean | 2.5 m | 0.717 | 0.656 to 0.765 | 0.607 | 0.791 | 0.193 | 0.085 |
| control group | 3 | mean | 7.5 m | 0.847 | 0.804 to 0.890 | 0.797 | 0.910 | 0.151 | 0.000 |
| control group | 3 | mean | 5 m | 0.330 | 0.180 to 0.521 | 0.124 | 0.701 | 0.662 | 0.000 |
| control group | 3 | mean | 2.5 m | 0.345 | 0.240 to 0.506 | 0.207 | 0.658 | 0.636 | 0.000 |

## Note

Checks after the runs, with the saved policies and no new training. The scripts are in `scratch/apf_claim/` and `scratch/break_claim/`. Their output files are gone, so run them again before you cite a number.

- **Most of the gain is not teamwork.** At 5 m, the catch goes from 0.106 (one pursuer) to 0.831 (three pursuers). A better hunter gives +0.20, the weaker push gives +0.39, and three pursuers together give +0.14.
- **The pursuers do use where their mates are.** With no contact, the three catch 0.895. If they also see their mates at a wrong place, they catch 0.60 to 0.63.
- **One pursuer can catch.** A plan search with no learning catches in 0.930 to 0.992 of 128 starts, over four reaches of the wall push. So one pursuer does not learn it in 1e9 steps, but the drone can do it.
- **Part 1 is not certain.** The t interval fits 5 seeds better than the bootstrap interval. For three pursuers at 5 m it is 0.784 to 0.866, so it crosses 0.80.
