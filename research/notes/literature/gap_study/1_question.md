# 1. What exactly do we ask?

**The job:** turn the frame of the README into a question that an experiment can answer with yes
or no. The frame is fixed. This part makes it exact.

- Write the top question in one sentence.
- Give the measure of each of the three meanings of "cannot". For the best-response evader, say
  how it trains, for how long, and how many of them make one score.
- Give the measure of the control group, and the test that shows that a game is fair.
- Say what game theory asks here: the result when both sides play their best. Name the score
  that the field uses for it.

**Raw material:** the README, the task specs of `chase`, Chen et al. 2016, Pierson et al. 2017,
Lanctot et al. 2017, Rudolph et al. 2026.

**Done when:** the question is one sentence, each meaning of "cannot" has its measure, and the
file says which result means yes and which means no.

## Result

Each quote below passed a search in the text of its PDF
(`scratch/gap_study/check_quotes.py`, with the list `quotes_part1.tsv`).

### The question

**In one pursuit game with real drone dynamics, with rules that do not change with the number
of pursuers: does a learned team of three still catch an evader that trained against this
team, while one learned pursuer, and three copies of it that do not work together, lose against
the evaders that trained against them?**

### Words

| word | meaning |
|---|---|
| pursuer side | one learned pursuer, a learned team of three, or the control group |
| `win_p` | the share of episodes that the pursuers win: `caught_e` + `crash_e` + `OOB_e` + half of `fail_pe`. It is the win rate of the pool runs in the task spec |
| best-response evader | a new evader that trains against one frozen pursuer side. The frozen side flies its mean action, as in eval |
| worst-case win, $W$ | the lowest `win_p` of one frozen pursuer side over its best-response evaders |

### The measures

| what | the measure | how | it holds when |
|---|---|---|---|
| "cannot", the main meaning | $W$ of the one learned pursuer | 4 best-response evaders for each frozen pursuer: 3 from random weights, each with its own seed, and 1 that starts from the last evader of the pursuer's pool run. PPO with the settings of the task, 5e8 steps each. Each one gets an eval of 4096 episodes | $W \le 0.50$, for the mean of 5 pursuer seeds and for the best seed |
| "cannot", weaker: no plan | `plan_1`: the share of starts where a plan search of one pursuer catches a fixed evader, flown in the full simulator | the search of `scratch/apf_claim/proofs.md`, "The plans" | `plan_1` $\le 0.50$, and the same search gives 0.80 or more for three pursuers |
| "cannot", weakest: training does not find the plan | `caught_e` of the one learned pursuer against a fixed evader, after the given steps | 5 seeds. Compare one pursuer and three at the same count of scene steps, and at the same count of samples | `caught_e` $\le 0.50$, and it changes by less than 0.02 over the last tenth of the steps |
| the team | $W$ of the learned team of three | as the first row | $W \ge 0.80$ |
| the control group | $W$ of three copies of the one-pursuer policy in the game of three. Each copy sees only the evader, and no two copies collide | as the first row. The evaders train against the frozen control group | $W$ of the team is higher |
| a fair game | the rule test and the ghost test | see "The fair test" | both pass |

- Each pursuer side comes from the same training: a pool run with the same settings and the
  same count of scene steps. A second table gives the same count of samples.
- Train a best-response evader until its curve is flat: `win_p` changes by less than 0.02 over
  the last 1e8 steps. If it is not flat, train it for 5e8 steps more, once.
- One number is the mean over the 5 pursuer seeds, with a 95 % t interval and a 95 % bootstrap
  interval. A line holds when the whole interval is on its side.
- A trained evader gives a one-sided answer. An evader that escapes shows that the frozen
  pursuers lose. An evader that fails does not show that the pursuers always win. So a low $W$
  is safe, and a high $W$ is only as good as the search for the evader.

Why 5e8 steps and 4 evaders:

- In our pool runs, a learning evader brings the catch of the frozen one-pursuer pool down to
  0.02 to 0.06 in each phase of 5e7 steps of its own. A new evader goes from 0.26 to 0.03 in
  its first phase (`scratch/gap_study/pool_phase.txt`, from `runs/00_pool_1v1`). So 5e8 steps
  are ten such phases.
- The field trains one best response of a fixed length. SACL: "A BR is trained for 200M
  samples in MPE and 400M in GRF". VolleyBots starts it from a trained policy: "we initialize
  the BR policy with the latest FSP policy". The lowest of 4 is stricter than both.

### The fair test

1. **The rule test.** The settings of the game of one and of the game of three differ in one
   value: the list of the roles. This changes the count of nets, the count of pairs that can
   collide, and the size of the inputs. Nothing else changes.
2. **The ghost test.** Fly the game of three with two pursuers as ghosts. A ghost has no net, it
   touches nothing, and the evader does not see it. On the same starts, `win_p` must be the
   same as in the game of one.

- The reward is a part of the learner, not a rule of the game. Each side takes the reward that
  trains it best.
- A scripted evader can pass both tests and still be unfair in effect. Our APF evader adds the
  pushes of all pursuers, so three pursuers meet another evader than one pursuer meets
  (`handoff.md`). A best-response evader has no hand-written rule. So the main meaning does
  not have this problem.

### Yes and no

| answer | the result |
|---|---|
| yes | one fair game exists where all three hold: $W$ of the team is 0.80 or more, $W$ of one pursuer is 0.50 or less, and $W$ of the team is above $W$ of the control group |
| no: one is enough | in each tested game where the team reaches 0.80, one pursuer is above 0.50 |
| no: no one can | in each tested game where one pursuer is at 0.50 or under, the team is under 0.80 |
| no: three tries | the team does not beat the control group |
| not decided | an interval crosses its line |

Part 5 adds one line to the yes: the team must also be above the formula line
$1 - (1 - W_1)^3$, with $W_1$ of one pursuer. This line is what three tries with no teamwork
give.

### What game theory asks

| idea | in plain words | source and quote |
|---|---|---|
| the value of the game | `win_p` when both sides play their best. For one start it says who wins. Pursuit theory calls this the game of kind | [Chen et al. 2016](https://repository.essex.ac.uk/16871/): "what conditions make capture possible for the pursuers or escape for the evader" |
| exploitability | the score of the field for "how far is a policy from unbeatable": what a best opponent takes from it | [Rudolph et al. 2026](https://arxiv.org/abs/2502.08938): "The metric associated to minimax guarantees is called exploitability". "Exploitability is the expected return of a worst-case opponent, called a best response" |
| NashConv | the same score for more than two players | [Lanctot et al. 2017](https://arxiv.org/abs/1711.00832): "how much each player gains by deviating to their best response (unilaterally)" |
| approximate exploitability | in a game too large for an exact answer, a trained best response gives the score | [SACL](https://arxiv.org/abs/2310.04796): "we keep each checkpoint fixed and train an adversarial policy to be the best response of the fixed policy to estimate the exploitability". [VolleyBots](https://arxiv.org/abs/2502.01932): "we fix the strategy on one side and train an approximate best response on the other side to maximize its utility, i.e., win rate" |
| joint-policy correlation | a score for policies that fit only the partners of their training | [Lanctot et al. 2017](https://arxiv.org/abs/1711.00832): "policies learned using InRL can overfit to the other agents' policies during training" |

| team-maxmin value | the value for a team against one opponent: the best worst-case result of a team whose members cannot agree on their moves during the game | [von Stengel and Koller 1997](http://www.maths.lse.ac.uk/Personal/stengel/TEXTE/geb1997.pdf): "team players the best payoff they can hope for, given their inability to coordinate." |

- Our $W$ is this score for one side. The exploitability of a pursuer side is the value of the
  game minus its $W$. We do not know the value of the game, so we compare $W$ between the
  pursuer sides.
- My reading, not checked: $W$ of a frozen team is the inner step of the team-maxmin problem.
  Our pursuers draw their actions each on its own, so they are a team that cannot agree
  during the game.

What the theory says for players that turn at once, with no time limit:

| case | result | source and quote |
|---|---|---|
| equal top speed, a closed convex space | one pursuer catches the evader in finite time. More pursuers do not change who wins | [Pierson et al. 2017](https://msl.stanford.edu/papers/pierson_intercepting_2017.pdf): "we guarantee the capture of all evaders in finite time". "subject to the same maximum speed". "we use a single pursuer in our proof of guaranteed capture, and it is easily seen that the results hold with multiple pursuers" |
| a faster evader, the open plane, speed ratio $a < 1$ | a ring needs more than $\pi / \arcsin a$ pursuers. A capture of a free evader needs more than 6 | [Chen et al. 2016](https://repository.essex.ac.uk/16871/): "the minimum number of the pursuers should be strictly greater than" $\pi / \arcsin a$. "only if the minimum number is greater than 6, the pursuers capturing one free superior evader is possible" |

- So this theory has no room for "one cannot, three can" at equal speed, and none for three
  slower pursuers in the open plane.
- My reading, not checked: the room for a yes is in what this theory leaves out. Our game has
  four such things: the limit of 10 s, the limit on thrust, the walls, and a net that must face
  the evader.

### My picks

Each one is a decision of the user. I took a pick and went on.

1. The score is `win_p`, not `caught_e`. An evader that leaves the box is not caught, but it
   loses. `caught_e` stands beside `win_p` in each table.
2. The lines are 0.80 and 0.50. The user approved these lines on 2026-12-02, for the claim
   about the APF evader.
3. 4 best-response evaders of 5e8 steps each, and 5 seeds for each pursuer side.
4. The control group meets its own best-response evaders. Its copies do not collide, as in the
   claim of 2026-12-02. A second number, with collisions on, stands beside it.
