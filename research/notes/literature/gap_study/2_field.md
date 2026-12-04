# 2. Who has answered it, or a part of it?

**The job:** a map of the nearest work, read at the source. About 15 to 25 papers.

One row for each paper:

- the task, and the model of the robot: point mass, velocity commands, or a real quadrotor model,
- the team sizes,
- the evader: scripted, learned with the team, or a best response to the frozen team,
- if it compares a team with one pursuer on the same task,
- the score, and if it flew real robots,
- the venue and the year, the link, and one short quote for the main claim.

Then a list with the title "No one shows this". Each line names the search that found nothing.

**Raw material:** the PDFs and their text copies in `research/papers/`, the web, and the "cited
by" lists of the anchor papers: Chen et al. 2016, de Souza et al. 2021, Li et al. 2026, Gavin and
Bronz 2026, Lowe et al. 2017.

**Done when:** the table and the list stand, and each row has its link and its quote.

## Result

Two search agents read the papers: one for the learned pursuit with robots, one for the theory
and the game side. Two agents in place of one is my pick. I checked each quote below against
the text of its PDF (`scratch/gap_study/check_quotes.py`, list `quotes_part2_final.tsv`). A
number with the mark (fig) comes from a figure or a table image. The agent read it, and I did
not check it.

### The map

Nearest first, in three groups. "One pursuer?" asks: does the paper compare a team with one
pursuer on the same task?

**Learned pursuers, drones and other robots**

| paper | task and robot model | team sizes | the evader | one pursuer? | score, real robots | venue | quote |
|---|---|---|---|---|---|---|---|
| [Gavin and Bronz 2026](https://arxiv.org/abs/2607.05939) | pursuers with nets catch one evader of equal ability in a box of 32 × 32 × 16 m. Real quadrotor model, thrust and body rates at 100 Hz | 3 against 1 | learned with the team, against a pool of frozen older opponents | no. It has only words on it: "In the rare case when the pursuers attempt a capture alone, it usually results in a failure as the evader can escape easily." | catch rate, 88.4 % for its best method. No real flight, no seed count | ICUAS 2026 | "a team of N pursuers and a single evader with identical manoeuvring capabilities" |
| [Li et al. 2026](https://arxiv.org/abs/2603.24238) | slower pursuers catch a faster evader in a round arena with obstacles, in a plane. Velocity commands, pursuers at 0.8 m/s | 2, 3, 4 against 1, and one learned pursuer alone | scripted APF, 0.8 to 2.0 m/s | yes, and the one pursuer is learned. With no obstacle: one catches 100 % at equal speed and 0 % of a faster evader, two catch 100 %. With obstacles, one catches 47.55 to 81.94 % | success rate, 150 flights. Real flights of 2 against 1. No seed count | RA-L 2026 | "the single pursuer in the 1-vs-1 Ablation fails physically against the faster evader" |
| [Xiao and Feroskhan 2024](https://arxiv.org/abs/2304.03443) | a runner drone must reach a target, and chaser drones try to stop it. Velocity commands of 1 m/s on a full drone model | 1 to 5 chasers against 1 runner | learned, in phases with one side frozen | yes, both sides learned, in one figure. The runner wins 47.61 % against 1 chaser and 33.35 % against 5 (fig) | runner success, 500 episodes. Three real Tello drones | IEEE Trans. Artif. Intell. 2024 | "more chaser drones could bring down the success rate slightly" |
| [de Souza et al. 2021](https://arxiv.org/abs/2010.08193) | slower pursuers catch a faster evader in a round arena, in a plane. Unicycle, the policy sets the turn rate | 1 to 8, one policy for each size | scripted | yes, the one pursuer is learned. The numbers are in figures only | capture rate. Three real drones at a fixed height | RA-L 2021 | "with one or two agents, all methods showed poor performance, as it is difficult to chase a faster evader with few agents" |
| [Kalanther et al. 2025](https://arxiv.org/abs/2511.05812) | two UAVs find and catch one evader on a city map. Grid world, no drone dynamics | 2 against 1 | a best response: a new evader trains against the frozen team | no | pursuer win rate: 80 % against the evader of its training, 3 % against the new evader (fig) | arXiv 2025, 4 pages | "pursuer performance degenerates whenever it faces an opponent on which it is not trained on" |
| [Chen, Yu et al. 2025](https://arxiv.org/abs/2409.15866) | three quadrotors catch a faster evader among obstacles, in 3D. Real quadrotor model, thrust and body rates | 3 against 1 | scripted potential field | no | capture rate, 3 seeds. Three real Crazyflies | RA-L 2025 | "The setup includes 3 quadrotors (max speed 1.0) pursuing an evader (speed 1.3), with a capture radius of 0.3" |
| [Llanes et al. 2026](https://coogan.ece.gatech.edu/papers/pdf/llanes2026marl.pdf) | evaders must reach a goal that pursuers defend. Simple multirotor, attitude and thrust commands | 2 against 2, 4 against 4 | the evader team learns. The pursuers are scripted | only on the evader side: copies of a one-evader policy win 23 %, a trained team wins 96.5 % | evader success. Four real Crazyflies | ICRA 2026, venue not checked | "This provides a naive approach without any cooperative training scenarios." |
| [Gavin, Lacroix and Bronz 2026](https://arxiv.org/abs/2603.16279) | one pursuer with a net against one evader of equal ability. The same drone model | 1 against 1 | learned with the pursuer | no | catch rate 66.5 to 78.8 %. Indoor flights | arXiv 2026 | "Because a single pursuer cannot intercept a faster evader alone, we assume the pursuer’s and the evader’s manoeuvring capabilities are identical." |
| [Sánchez Roncero et al. 2026](https://arxiv.org/abs/2506.02849) | 1 against 1 in a small arena. Thrust and body rates at 50 Hz | 1 against 1 | learned: each generation is a best response to a mix of frozen opponents | no | win-rate matrix, 3 seeds. 42 real flights | arXiv v3, 2026 | "trains new approximate best responses against mixtures of that population instead of against a single opponent" |
| [Tang et al. 2026](https://arxiv.org/abs/2608.14135) | 1 against 1: the pursuer keeps the evader in its camera view. Thrust and body rates | 1 against 1 | learned | no | share of time in view, 2 seeds. Real flights | RA-L 2026 | "Future work will test the observed training phenomena in larger free space, cluttered environments, and heterogeneous multi-agent games" |
| [Yang et al. 2023](https://april.zju.edu.cn/wp-content/papercite-data/pdf/yang2023lsp.pdf) | many slower pursuers catch several faster evaders among obstacles. Unicycle | 16 against 4 and larger | learned at the same time | no | success rate against the evaders of other training runs. Six real robots | IROS 2023 | "It becomes challenging to differentiate whether a successful capture is a result of the pursuer’s strong performance or the evader’s poor performance." |

**Learned pursuers in simple worlds, and the method of the frozen opponent**

| paper | task and robot model | team sizes | the evader | one pursuer? | score, real robots | venue | quote |
|---|---|---|---|---|---|---|---|
| [Tsutsui et al. 2024](https://elifesciences.org/articles/85694) | predators catch one prey in a square. Point mass | 1, 2, 3 | learned with the team | yes. Slow predators: one rarely wins, and two and three win more (fig). Equal or fast predators: one wins 0.99. The line for "no teamwork" is a formula, not a played group | share of hunts that win. No robots | eLife 2024 | "For the slow condition, a solitary predator was rarely successful" |
| [Li et al. 2019, M3DDPG](https://ojs.aaai.org/index.php/AAAI/article/view/4327) | particle world: 3 slower predators, 1 faster prey | 3 against 1 | a best response: a new prey trains from zero against the frozen team | no | reward of the frozen team, as a curve. No robots | AAAI 2019 | "to train the disruptive adversary from scratch under the" |
| [Chen et al. 2024, SACL](https://arxiv.org/abs/2310.04796) | particle world: 3 slower predators, 1 faster prey | 3 against 1 | a best response to each frozen checkpoint, for both sides | no | approximate exploitability, 3 seeds. No robots | AAAI 2024 | "train an adversarial policy to be the best response of the fixed policy" |
| [Xue et al. 2021, NSG-NFSP](https://arxiv.org/abs/2106.00897) | police units stop an attacker on a road graph. Moves on a graph, no dynamics | 4 units under one player | a best response: a DQN attacker trains against the frozen defender | no | worst-case value of the defender. No robots | IJCAI 2021 | "it is intractable to calculate exact worst-case defender" |
| [Grupen et al. 2022](https://arxiv.org/abs/2106.11156) | 3 pursuers catch a faster evader in a world with no walls. Velocity commands | 3 | scripted potential field | no. It has a control group: scripted greedy pursuers that ignore their mates | capture success by speed ratio. No robots | AAMAS 2022 | "Greedy pursuit therefore represents independent" |
| [Barton et al. 2018](https://arxiv.org/abs/1807.08663) | particle world: 3 slower predators, 1 prey | 3 against 1 | learned | no. It has a control group of scripted chasers. A causal test finds almost no more teamwork in the learned team | mean reward, and a measure of who moves whom. No robots | IHSED 2018 | "that performance metrics alone are not sufficient for measuring collaboration." |
| [Gleave et al. 2020](https://arxiv.org/abs/1905.10615) | two-player robot games in MuJoCo | 1 against 1 | a best response: a new adversary trains against the frozen agent | no | win rate of the new adversary, the best of 5 seeds. No robots | ICLR 2020 | "Our attack provides some amount of testing by constructively lower-bounding the exploitability of a" |

**No learning: hand rules and theory**

| paper | task and motion model | team sizes | the evader | one pursuer? | score | venue | quote |
|---|---|---|---|---|---|---|---|
| [Janosov et al. 2017](https://arxiv.org/abs/1701.00284) | chasers with hand rules catch a faster prey in a closed arena, 2D and 3D. Both sides have a cap of 6 m/s² on acceleration, and a delay | 1 to many | scripted | yes. One and two chasers never catch. The best group has 3 chasers in 2D and 5 in 3D. Chasers that do not interact never catch | share of chases that end in a catch | New J. Phys. 2017 | "two chasers have no chance ever to catch the faster prey" |
| [Hayoun and Shima 2017](https://doi.org/10.1007/s10957-017-1142-z) | the last phase of an interception. Constant speeds, and a bounded side acceleration with a lag for all three players | 2 against 1, set against 1 against 1 | optimal by theory | yes. The second pursuer makes the capture zone larger. For pursuers stronger than the evader, this needs no teamwork | miss distance that is sure | J. Optim. Theory Appl. 2017 | "does not result from cooperation or coordinated maneuvers, but from their presence." |
| [Zhou et al. 2020](https://par.nsf.gov/servlets/purl/10310366) | pursuers and an evader of equal speed in a closed 2D arena. Players that turn at once | 1, 2, 3 | any evader | yes. One pursuer needs a capture radius, and its time grows faster than the arena. Two catch with radius zero. Three catch among obstacles | a sure capture and its time | SIAM J. Control Optim. 2020 | "highlights the performance gap between one pursuer and two pursuers" |
| [Casini and Garulli 2020](https://arxiv.org/abs/2001.09048) | 3 pursuers of equal speed catch one evader in the open plane | 3 | optimal by theory | no. It sets a team against pursuers that do not see each other | capture time | arXiv 2020 | "the cooperation cannot reduce the capture time by more than one half" |
| [Chen et al. 2016](https://repository.essex.ac.uk/16871/) | slower pursuers catch a faster evader in the open plane. Players that turn at once | more than 6 | optimal by theory | no, a count only | capture is sure or not | Automatica 2016 | "the minimum number of the pursuers should be strictly greater than" |
| [Lewin 1986](https://doi.org/10.1007/BF00941070) | one slower pursuer and a faster evader in a round arena | 1 against 1 | optimal by theory | no. One pursuer wins from each start only with a large capture radius: 0.244 of the arena radius for an evader 1.5 times faster | the capture radius that is needed | J. Optim. Theory Appl. 1986 | "are confined to a circular arena" |
| [von Stengel and Koller 1997](http://www.maths.lse.ac.uk/Personal/stengel/TEXTE/geb1997.pdf) | a team of players against one adversary, in a finite game with no motion | n against 1 | optimal by theory | the team as separate players gets less than the team as one player | team-maxmin value | Games Econ. Behav. 1997 | "team players the best payoff they can hope for, given their inability to coordinate." |

### The lead of the README, after the check

| the lead | verdict | the nearest miss, and what it lacks |
|---|---|---|
| "No paper compares a learned team with one learned pursuer on the same task with real drone dynamics" | holds in a strict form only: thrust and body-rate actions, and a capture task | Xiao and Feroskhan 2024 trains 1 to 5 chasers against a learned runner. It lacks thrust and body-rate actions, a pure capture task, a control group, seeds, and numbers in the text. Li et al. 2026 and de Souza et al. 2021 have a learned single pursuer, with a scripted evader and no drone dynamics |
| "None scores a team against a best-response evader" | false in simple worlds. It holds with drone dynamics | M3DDPG, SACL and NSG-NFSP do it in a particle world or on a graph. Kalanther et al. 2025 does it for two UAVs in a grid world: 80 % falls to 3 %. None compares team sizes, and none has a control group |
| "No theory covers a team when both sides have a limit on acceleration" | false as written | Hayoun and Shima 2017 solve 2 against 1 with bounded acceleration, for the last phase of an interception. No theorem gives the count of pursuers in a closed arena with limits on speed and acceleration for both sides |

Four more facts that change our frame:

- **A team can beat one pursuer with no teamwork.** Hayoun and Shima 2017 show it in theory:
  the gain comes "from their presence". Barton et al. 2018 show it for learned predators. So
  the control group is needed.
- **The rules or the reward change with the team size in the team papers.** de Souza et al.:
  "We introduce the formation score when there are at least two agents". Gavin and Bronz put
  only the evader into a smaller volume: "with the evader constrained in a smaller volume of
  size 12 × 12 × 6 meters in the centre of the arena".
- **The team papers give few seeds.** None of them gives more than 3 training seeds.
- **The game of Gavin and Bronz 2026 is our game.** The same box, the same drone model, nets,
  equal ability, both sides learned. It has three pursuers only, no best response to its last
  team, and no control group.

### No one shows this

Each line names one search that found nothing. The full list of queries is in
`scratch/gap_study/field/search_log.tsv`.

1. A learned team against one learned pursuer on one capture task with thrust and body-rate
   actions. Search: `pursuit-evasion reinforcement learning quadrotor "1v1" "2v1" "3v1" capture rate learned pursuers team size comparison`.
2. A team scored against a new evader that trains against the frozen team, with drone
   dynamics. Search: `"best response" OR "exploitability" evader trained against frozen pursuer team multi-UAV pursuit reinforcement learning drones`.
3. The worst-case catch by team size: a best-response evader against one frozen pursuer and
   against a frozen team. Search: `"exploitability" OR "best response" pursuit-evasion "number of pursuers" OR "team size" one pursuer versus team learned evader trained against fixed pursuers comparison`.
4. A control group of N copies of the learned one-pursuer policy. Search: `pursuit-evasion reinforcement learning baseline "copies of the" single-pursuer policy "without cooperation" OR "non-cooperative" team compared "single pursuer" capture rate learned evader`.
5. A check that no rule and no reward term changes with the team size. Search: `"fair comparison" team size pursuit-evasion reinforcement learning "same reward" "same rules" one pursuer versus multiple pursuers quadrotor learned "capture radius" unchanged`.
6. A map of the catch rate over speed ratio and team size for learned pursuers. Search: `"speed ratio" "number of pursuers" reinforcement learning learned pursuers capture success map "minimum number of pursuers" drones simulation faster evader study`.
7. Theory for the count of slower pursuers in a closed arena when both sides have limits on
   speed and acceleration. Search: `multiple pursuers one evader "double integrator" both players bounded acceleration capture guarantee differential game "number of pursuers" theorem`.
8. A rule for how many best responses make one score. No search: no paper that the agents read
   gives one.

### What our older report had wrong

- Li et al. 2026: the run with one pursuer goes up to an evader 2 times faster, not 2.5 times.
  One pursuer catches 100 % at equal speed.
- Llanes et al. 2026: the pursuers are scripts. The learned side is the evader team.
- Tang et al. 2026: the accepted version says that plain self-play gives the best mean. Only
  the first version spoke of a collapse.
- Casini and Garulli 2020: "half the time" sets a team against pursuers that do not see each
  other, in the open plane. It is not a bound for a team against one pursuer in a box.
- Mammadov and Ranasinghe, and Yan et al.: both are for faster pursuers.

### How the search ran, and its limits

- 85 web searches, none failed. 11 "cited by" lists: Chen 2016, de Souza 2021, Pierson 2017,
  Tsutsui 2024, Grupen 2022, Lowe 2017 by key words, and five more. OpenAlex and Semantic
  Scholar list no paper that cites Li et al. 2026, and one that cites Gavin and Bronz 2026.
- Thin: the agents read only the titles of the 369 papers that cite MADDPG and name pursuit.
  The search for control groups in simple worlds is thinner than the search for theory.
- Not read, because no free copy came:

| paper | why it matters |
|---|---|
| Li, Pan, Hu, Liu and Ge 2026, "Second-Order Cooperative Pursuit-Evasion Games With One Superior Evader", IEEE Trans. Cybern. | the nearest theory paper: slower pursuers with acceleration dynamics |
| Zhang et al. 2023, "Game of Drones", IEEE TNNLS | learned multi-UAV pursuit |
| "Learning Continuous Obstacle-Rich Pursuit for Drone Swarms", IROS 2026 | both sides learn in phases, real flights. Team against one: not checked |
| "A Constrained Stochastic Game Approach to Pursuit-Evasion Problem", IEEE TIE 2025 | N against 1, both sides learned, four-legged robots |
| Hayoun and Shima 2017, the n-on-1 paper in Automatica | point capture with bounded controls |
| Sánchez Roncero et al., arXiv v4 of November 2026 | we read v3 |
