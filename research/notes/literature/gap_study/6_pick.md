# 6. What do we do?

**The job:** give the user what the pick needs. Do not wait for the user. The user and the
supervisor pick after the study ends.

- Rank the candidates that survived part 5, with one reason for each place.
- For the first one, design its kill test as an experiment log, by
  `research/notes/experiment_logs/README.md`. Do not run it.
- List the questions for the supervisor.

**Raw material:** the results of parts 4 and 5.

**Done when:** the ranking, the design of the kill test and the questions stand.

## Result

### The ranking

| place | candidate | the one reason |
|---|---|---|
| 1 | **A, the top question, with E as its second result** | It is the only candidate that the reviewer was not able to call known. Both results give a claim: the team beats three copies of one pursuer, or it does not. |
| not ranked | E alone | A "no" needs about 10 seeds and a margin set before the runs. It is stronger as the second result of A. |
| ✗ | B, the map | A sweep with no reason for its borders. Its box axis is one figure of A. |
| ✗ | C, the second look | Known since Gleave et al. 2020. Its attack is the method of A. |
| ✗ | D, the method | It is FXP in a new domain. It is one section of A, if the team of A falls. |

The study that follows from this is one paper: **a learned team, one learned pursuer and three
copies of it, on real quadrotor dynamics, each one scored against evaders that train against
it.** Its first lines must say what is known from Li et al. 2026, Janosov et al. 2017, Gavin
and Bronz 2026 and Gleave et al. 2020.

The largest risk is the third result: **no one can.** Our pool runs point to it for the game
of today (part 4). Then the first decision is about the game, and it is the first question for
the supervisor.

What the plan of A holds after part 5:

| what | why |
|---|---|
| the control group in two forms, and the formula line $1 - (1 - W_1)^3$ | 0.80 against 0.50 is what three tries with no teamwork give |
| an attacker check before each use | a weak evader makes each side look safe |
| a second attacker of another kind: a plan search for the evader | $W$ from one recipe is only a ceiling |
| the curve of $W$ over the budget and the count of the evaders | 4 evaders of 5e8 steps is a free choice |
| 10 seeds, and the game picked on two seeds and confirmed on new ones | the reviewers ask for the spread, and for no picking |
| FRPN and one pursuit rule from theory under the same attack | a baseline from outside |
| flights with noise and delay | there is no real swarm |

With these, my estimate of the cost of A grows from 150 to about 400 GPU hours. It is not
measured.

### The kill test of A, as an experiment log

The runs are not started. They need new code first, and the study changes no code. The text
below has the shape of `research/notes/experiment_logs/README.md`. My pick for its place:
`research/notes/experiment_logs/chase_worst_case/01_frozen_last.md`.

#### 01_frozen_last

**Question:** In the default box, how low do new evaders bring the win rate (`win_p`) of a frozen pursuer side: one pursuer, three pursuers, and three copies of the one pursuer?
**Setup:** `chase`, presets `default` and `3v1`: a new evader learns to escape from one frozen pursuer side, and the pursuers do not learn.
**Test:** The frozen pursuer side, five kinds, each from two pool runs. The start of the evader, two kinds. Seeds 0 to 2 for the evader.
**Runs:** RCI, `tools/rci/sweeps/01_frozen_last.sh`, 36 jobs.

- `win_p` is the share of episodes that the pursuers win: `caught_e` + `crash_e` + `OOB_e` +
  half of `fail_pe`. $W$ of a frozen side is its lowest `win_p` over its evaders.
- The frozen sides come from the pool runs `runs/00_pool_1v1/base` and
  `runs/01_pool_steps/steps1.4e9`, seeds 0 and 1 of each. A frozen side flies its mean action.

| frozen side | what it is | evaders for each pool run |
|---|---|---|
| `one_08` | `pursuer_08` of the run with one pursuer | 3 new |
| `three_08` | `pursuer_08` of the run with three pursuers | 3 new |
| `one_13` | the last pursuer of the run with one pursuer | 3 new, 1 warm |
| `three_13` | the last team of the run with three pursuers | 3 new, 1 warm |
| `copies_13` | three copies of `one_13` in the game of three. Each copy sees only the evader, and no two copies collide | 3 new, 1 warm |

- A new evader starts from random weights. A warm evader starts from `evader_13` of the pool
  run. Each one trains for 5e8 steps with the settings of the pool runs, and gets an eval of
  4096 episodes.
- **The attacker check.** The win-rate table of each pool run gives a ceiling for `one_08` and
  `three_08`: 0.017 and 0.055 for one pursuer, 0.220 and 0.117 for three
  (`scratch/gap_study/pool_worst.txt`). The check passes when the new evaders reach the ceiling
  plus 0.05 or lower, in both pool runs. If it fails, the evaders are too weak, and the other
  rows say nothing. Then the steps double.
- **The rules.** The default box is dead for the top question if one of these holds in both
  pool runs:
  1. $W$ of `three_13` is under 0.50: no one can.
  2. $W$ of `one_13` is above 0.50: one is enough.
  3. $W$ of `three_13` is less than 0.10 above $W$ of `copies_13`: three tries.
- If the two pool runs do not agree, the answer is "not decided", and three more seeds run.
- The table also gives the formula line $1 - (1 - W)^3$ for `one_13`.
- **The prediction,** written before the runs. The attacker check passes. $W$ is 0.03 for
  `one_13`, 0.15 for `three_13` and 0.10 for `copies_13`. So the default box is dead by rule 1.
  The reason: after 5 generations of later evaders, the pool tables give 0.02 to 0.06 for one
  pursuer and 0.12 to 0.22 for three. An evader that trains against one side alone is at least
  as strong.
- The top question is dead only if each of three boxes is dead. The next experiment asks the
  same in two smaller closed boxes, with new pool runs.
- My estimate of the cost is 7 GPU hours.

My picks in this design:

1. The name and the folder.
2. Generation 8 for the attacker check.
3. 3 new evaders and 1 warm evader of 5e8 steps, from part 1.
4. The control group in one form only, with no collisions, as in the claim of 2026-12-02. So
   the batch script stays under 40 jobs.
5. The three rules and their lines: 0.50, 0.50 and 0.10.
6. The frozen sides come from the pool runs of 2026-11-26. Their teams trained with the team
   reward. So a dead box holds for these teams only, and the next experiment trains teams with
   both rewards.

The code that the runs need first:

1. A way to train one side against a frozen network of another run.
2. A way to start a learner from saved weights, for the warm evader.
3. The control group as a frozen side: the one-pursuer network gets its input of one other
   drone, and the copies do not collide.

The results table, to agree in the chat before the runs. One row for each frozen side and pool
run:

| frozen side | pool run | $W$ | the evader that gives $W$ | mean `win_p` of its evaders | `caught_e` at $W$ | ceiling from the pool table | formula line |
|---|---|---|---|---|---|---|---|

### Questions for the supervisor

1. **The game.** The top question needs a game where a team holds against a new evader. Which
   values can we change: the size of the box, the time limit, the net, the speed ratio? Which
   ones does the use case fix?
2. **Equal drones or a faster evader.** The papers that show a gain of a team use slower
   pursuers (Li et al. 2026, Janosov et al. 2017, Tsutsui et al. 2024). At equal speed and with
   no time limit, the theory gives the win to one pursuer (Pierson et al. 2017). Which case is
   ours?
3. **The meaning of "cannot".** Is "it loses against a new evader that trains against it" the
   right bar for the paper, if the result is that no learned pursuer side holds?
4. **The control group.** Do copies that cannot collide count, or must the copies fly in the
   full game? Do copies with a plain avoidance rule still count as "no teamwork"?
5. **Gavin and Bronz 2026 play our game.** Do we write to them? Is their code open? Not
   checked.
6. **No real swarm.** Is a paper in simulation only right for the group? One such paper passed
   at CoRL 2025. The reviewers of part 3 ask for noise, delay and a check of the simulator.
7. **The venue.** Machine learning (NeurIPS, ICLR, AAAI) or robotics (ICRA, RA-L)? AAMAS has the
   rank A now, not A*.
8. **The compute.** The plan of A needs about 400 GPU hours on RCI. Is this in reach?
9. **The papers that we did not read.** The list is at the end of part 2. The first one is the
   nearest theory paper, by Li, Pan, Hu, Liu and Ge 2026.
