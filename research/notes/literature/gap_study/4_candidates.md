# 4. Which questions can we chase?

**The job:** three to five candidate questions for the paper. Each one stays in pursuit-evasion
with drones, and each one keeps the frame of the README.

For each candidate:

- the claim of the paper, in one sentence,
- the nearest paper of part 2, and the difference,
- why the field cares,
- the proof that a reviewer needs, from part 3,
- what we have for it, and what we lack,
- the cost in GPU hours,
- the main risk,
- the kill test: the cheapest experiment that can show that the idea is dead, and the result
  that kills it.

One candidate is the top question of the user, in its sharpest form.

**Raw material:** the results of parts 1 to 3, our code and our run files.

**Done when:** each candidate has all eight points, and none of them needs a new search to be
understood.

## Result

Five candidates. A is the top question of the user, in its sharpest form. "Demand 1" to
"demand 5" are the five demands of part 3. $W$ is the worst-case win of part 1.

This part stands as the reviewer of part 5 got it. Part 5 changed the claim and the kill test
of A, and part 6 holds the new kill test.

| | candidate | the claim, in short | GPU hours | what kills it |
|---|---|---|---|---|
| A | the top question | three can, one cannot, and copies of one cannot | 110 to 150 | the gap between three and one is under 0.30 in three boxes |
| B | the map | where a team pays, by box, time and speed | about 220 | three and one differ by less than 0.10 at each point |
| C | the second look | the catch rates of the papers are too high | about 70 | a new evader does not bring the team down |
| D | the method | training against new evaders makes a team hard to beat | about 250 | $W$ rises by less than 0.10 |
| E | presence or teamwork | three copies of one pursuer do as well as a trained team | about 60 | the team beats the copies by 0.10 or more |

One experiment is the first kill test of A, C and E: train new evaders against the frozen last
pursuers of our four pool runs. It costs about 3 GPU hours.

### Our own numbers behind the candidates

The win-rate tables of our four pool runs hold a first view of $W$. A row is one frozen pursuer
side. The number is its lowest `win_p` over all evaders of its table
(`scratch/gap_study/pool_worst.txt`, from `runs/00_pool_1v1` and `runs/01_pool_steps`).

| pursuer side | frozen at generation | evader generations after it | lowest `win_p`, seed 0 | seed 1 |
|---|---|---|---|---|
| one pursuer | 13, the last | 0 | 0.772 | 0.135 |
| one pursuer | 12 | 1 | 0.658 | 0.197 |
| one pursuer | 10 | 3 | 0.145 | 0.116 |
| one pursuer | 8 | 5 | 0.017 | 0.055 |
| three pursuers | 13, the last | 0 | 0.839 | 0.643 |
| three pursuers | 12 | 1 | 0.744 | 0.433 |
| three pursuers | 10 | 3 | 0.450 | 0.208 |
| three pursuers | 8 | 5 | 0.220 | 0.117 |

- The game: the default box of 32 × 32 × 16 m, 10 s, the same drone on both sides. The runs of
  three pursuers used the team reward.
- A frozen side falls as later evaders train, for one pursuer and for three. Three pursuers
  fall more slowly.
- These numbers are a ceiling for $W$, not $W$. A later evader trained against a mix of all
  older pursuers, not against this one alone.

The costs behind each number of GPU hours:

| run | time on one A100 | source |
|---|---|---|
| a pool run of 1.4e9 steps | 0.45 h for one pursuer, 0.67 h for three | `seconds` in `metrics.csv` of the four pool runs |
| 1e9 steps against a pilot | 16 to 19.5 min for one pursuer, 25.5 to 28.5 min for three | `handoff.md` |
| a best-response evader of 5e8 steps | 0.15 h against one pursuer, 0.23 h against three. My estimate from the rows above, not measured | |
| one pursuer seed with its 4 evaders | 1.05 h for one pursuer, 1.6 h for three, 0.9 h for the control group | the sum |

What each candidate lacks in the code. The study changes no code, so these are open:

1. **A trainer for a new evader against one frozen pursuer side of another run.** The parts
   exist: `seats.pool_seat` flies a frozen network, and `Piloted` in `runner.py` trains one
   side against a seat. A new phase class must join them.
2. **The control group as a frozen side.** The one-pursuer network reads an input 28 wide. A
   pursuer in the game of three gets 44. An adapter must cut the input.
   `scratch/apf_claim/s6_control.py` does this for eval flights only.
3. **A preset with two pursuers.** `roles` takes any count.
4. **The ghost test** of part 1.

### A. The top question, in its sharpest form

| point | |
|---|---|
| claim | In a game of capture with nets on real quadrotor dynamics, with rules that do not change with the team size, a learned team of three keeps a worst-case win of 0.80 or more against evaders that train against it. One learned pursuer, and three copies of it that do not work together, fall to 0.50 or less. |
| nearest paper | Gavin and Bronz 2026 play our game. They have three pursuers only, the evader of their own pool, no control group, and they put only the evader into a smaller volume. Li et al. 2026 set a team against one learned pursuer, with a scripted APF evader, velocity commands and a plane. |
| why the field cares | Each team paper says that a team is needed. None tests it against an evader that adapts. Theory and simple worlds say that presence alone can give the gain (Hayoun and Shima 2017, Barton et al. 2018). |
| proof that a reviewer needs | The best-response score with its recipe and its curves, and a sign that it is strong (demand 4). The control group (demand 2). 5 seeds or more with intervals (demand 3). Baselines from outside: FRPN, and a pursuit rule from theory such as Pierson et al. 2017 (demand 2). The tests against the MRS C++, and flights with noise and delay (demand 5). The reason for the gain: what the team does, shown with a wrong view of the mates (demand 1). |
| what we have | The game. Pool training for one and three pursuers. Four pool runs with each frozen pursuer on disk. The win-rate tables. The control group for eval flights. The tests against the C++. |
| what we lack | The four code points above. A pursuit rule from theory as a baseline. Flights with noise and delay. |
| cost | One game: 5 seeds × (1.05 + 1.6 + 0.9) h, about 18 h. Three boxes and two time limits are six games: about 110 h. With two pursuers: about 150 h. |
| main risk | **No one can.** In the game of today a frozen team falls too (the table above). The second risk is **three tries**: against the APF evader, our team did not beat the control group under the plain APF (`handoff.md`). |
| kill test | Stage 1: train 4 new evaders against each frozen last pursuer of the four pool runs. 16 runs, about 3 h. Stage 2: the same in two smaller closed boxes, each with new pool runs of two seeds. About 11 h. **It is dead if $W$ of three minus $W$ of one is under 0.30 in all three boxes.** The claim needs 0.80 against 0.50. |

### B. The map of where a team pays

| point | |
|---|---|
| claim | The worst-case win of one, two and three learned pursuers, over the size of the box, the time limit and the speed ratio, splits the games into three regions: one is enough, a team is needed, and no one can. The theory for players that turn at once puts the borders in the wrong place. |
| nearest paper | Li et al. 2026 sweep the evader speed for 1 to 4 pursuers, with a scripted evader. Janosov et al. 2017 sweep the team size with hand rules and a cap on acceleration. Tsutsui et al. 2024 have 1, 2 and 3 predators at three speeds, as point masses. None has real drone dynamics with a best response and a control group. |
| why the field cares | How many interceptors does a defence need? Theory answers only for players that turn at once (part 2, "No one shows this", lines 6 and 7). |
| proof that a reviewer needs | All of A, at each point of the map. The lines of the theory as baselines: the count of Chen et al. 2016, the capture radius of Lewin 1986, the time bound of Zhou et al. 2020. A reason for each border, or the map is only a sweep (demand 1). |
| what we have | All of A. The weak drone gives the speed ratios: our runs used 0.33, 0.50 and 0.67. Presets for three box sizes. |
| what we lack | All of A. |
| cost | 3 ratios × 3 boxes × 5 seeds × (1.05 + 1.35 + 1.6 + 0.9) h: about 220 h. |
| main risk | The map has no middle region: no one can in each cell, or one is enough in each cell. Then it is a table with no finding. |
| kill test | The three boxes of the kill test of A are three points of the map. **It is dead if $W$ of three and $W$ of one differ by less than 0.10 at each point.** |

### C. The second look at the catch rates

| point | |
|---|---|
| claim | The catch rates that the papers on learned pursuit report, against scripted evaders or the evaders of their own training, are too high. An evader that trains against the frozen team cuts its win rate by more than half. A claim that one pursuer cannot catch a scripted evader falls to a plan search. |
| nearest paper | Gleave et al. 2020 do this for two-player robot games. Kalanther et al. 2025 show a fall from 80 % to 3 % in a grid world, on 4 pages. Yang et al. 2023 name the problem. None has teams of drones on real dynamics, team sizes, or a plan search. |
| why the field cares | Each team paper of part 2 scores against a script or against the evader of its own training. Gavin and Bronz 2026 report a catch of 88.4 %, and Li et al. 2026 report up to 100 %. |
| proof that a reviewer needs | A published setting, played again: the game of Gavin and Bronz 2026 is ours. The recipe of the best response (demand 4). A positive part: the reviewers of Gleave et al. asked for "the positive one that shows how to train DRL to be (more) robust". An answer to "not really surprising" (demand 1). |
| what we have | The plan search: the plans of one pursuer catch 0.93 to 0.99 of the APF evader, where the trained pursuers reach 0.10 to 0.86 (`scratch/apf_claim/s4_proof.txt`, `handoff.md`). The table above. |
| what we lack | Code point 1. The setting of another group in our simulator: Li et al. 2026 fly velocity commands in a plane. |
| cost | 20 frozen sides × 4 evaders × 0.2 h: 16 h. The positive part: about 50 h. About 70 h. |
| main risk | A reviewer calls it not new after Gleave et al., and not surprising. One simulator carries the whole claim. |
| kill test | Stage 1 of A. **It is dead if $W$ of the last team stays less than 0.10 under its win rate against the last evader of its pool,** 0.839 and 0.643. |

### D. The method: train against new evaders

| point | |
|---|---|
| claim | A pursuit team that trains against new best-response evaders of its own frozen copies reaches a higher worst-case win than a team from pool training, on real quadrotor dynamics. |
| nearest paper | FXP (Xu et al. 2023, in our index) trains one main policy and a population of best responses against it, in games with no robot dynamics. Gavin and Bronz 2026 use a pool with priorities. M3DDPG trains for the worst case in a particle world. |
| why the field cares | It is the positive result that the reviewers of Gleave et al. asked for. $W$ is the score that reviewers ask for (demand 4). |
| proof that a reviewer needs | Baselines: plain self-play, the pool with priorities, our pool. Each one tuned in the same way: Rudolph et al. 2026 show that methods from game theory do not beat plain PPO under fair tuning. 5 seeds or more (demand 3). Ablations. |
| what we have | Pools with the opponent mix. |
| what we lack | Code point 1. A loop that adds new evaders to a pool. |
| cost | 4 methods × 5 seeds × 2 team sizes × 2.5 h: 100 h. With tuning: about 250 h. |
| main risk | The method does not win. A reviewer calls it "a marginal variation" of a known method. |
| kill test | After stage 1 of A: one team trains on with the four new evaders in its pool, and then gets 4 new evaders. About 2 h. **It is dead if $W$ rises by less than 0.10.** |

### E. Presence or teamwork

| point | |
|---|---|
| claim | Most of what a learned team of drones adds to one pursuer is presence, not teamwork. Three copies of the one-pursuer policy that ignore each other reach the worst-case win of the trained team. |
| nearest paper | Barton et al. 2018: learned predators in a particle world show almost no more teamwork than scripted chasers. Hayoun and Shima 2017: in theory the gain comes "from their presence". Llanes et al. 2026 have the control group on the evader side, and there the copies fail. None has it on the pursuer side with drones. |
| why the field cares | Teamwork that appears by itself is the headline of the team papers. None has a control group of copies (part 2, "No one shows this", line 4). |
| proof that a reviewer needs | The control group with and without collisions. Flights with a wrong view of the mates. 5 seeds or more, in more than one game (demand 3). A game where teamwork must appear: Tsutsui et al. 2024 need a prey that one hunter cannot catch. |
| what we have | Against the APF evader: the team does not beat the control group at any reach under the plain APF. But in the game with the mean push, a team with a wrong view of its mates falls from 0.895 to 0.60 to 0.74, so it does use its mates (`handoff.md`). The signs point both ways. |
| what we lack | Code points 1 and 2. |
| cost | As its own paper: 3 games × 5 seeds × 3.55 h, about 55 h, and the eval flights. About 60 h. On top of A: about 15 h. |
| main risk | It is one half of A. If the team beats the copies, E is dead and A lives. A "no" holds only for the games that we test. |
| kill test | With stage 1 of A: 4 new evaders against each of two control groups. About 2 h. **It is dead if $W$ of the team is above $W$ of the control group by 0.10 or more in both seeds.** |
