# 5. Why does a reviewer reject each one?

**The job:** attack each candidate before we spend a run on it.

- Start a new agent. Give it only the results of parts 2, 3 and 4. It does not get our hopes.
- It writes the strongest rejection of each candidate, as a reviewer of the venue: what is not
  new, what the proof lacks, which baseline is missing, and which paper already did it.
- The author of part 4 then answers each point in one line: how to fix it, or that no fix exists.

**Raw material:** the results of parts 2, 3 and 4, and the papers.

**Done when:** each candidate has its rejection and its answers, and each candidate that does
not survive has a mark.

## Result

A new agent wrote the rejections. It got only the results of parts 2, 3 and 4, and the papers.
I checked its six quotes against the PDFs (`scratch/gap_study/quotes_part5.tsv`), and its
claims about the table of Gavin and Bronz 2026, the defence of Gleave et al. 2020 and the
formula of Tsutsui et al. 2024 against the text copies. Each one holds. The answers are mine,
as the author of part 4.

"The formula" is formula (11) of Tsutsui et al. 2024, $H_n = 1 - (1 - H_1)^n$: the win of $n$
pursuers that hunt alone and do not disturb each other.

### What survives

| | candidate | verdict of the reviewer | after my answers |
|---|---|---|---|
| A | the top question | weak reject | **survives**, with the control group and the formula line inside its claim and its kill test |
| E | presence or teamwork | weak reject | **survives only inside A**, as the other result of the same study |
| B | the map | reject | ✗ **does not survive** as a paper. It stays as one figure of A |
| C | the second look | reject | ✗ **does not survive**. Its attack becomes the method of A |
| D | the method | reject | ✗ **does not survive**. It is FXP in a new domain |

### The attack that hits all five

| the rejection | my answer |
|---|---|
| Each claim is a difference of two $W$ values, and $W$ is only a ceiling for the true worst case. It comes from a few PPO evaders with one fixed budget. Timbers et al. 2022: "is a lower bound on the true value" | True. This is the main work of the paper, and the four fixes below go into the plan. |
| No run shows that the ceiling is tight, or equally tight on the two sides | Fix in part. First an **attacker check**: against an old frozen pursuer with a known weak spot, the recipe must find it. Then a **second attacker of another kind**: a plan search for the evader. Then a **curve** of $W$ over the budget and over the count of evaders, for both sides. No fix exists for a proof of "equally tight": the claim stays "we did not bring the team under this value with this attack". |
| The count of 4 evaders is a free choice | Fix: the curve over the count, from 1 to 8. |
| The bars of the kill tests, 0.10 to 0.30, are under the spread of two seeds: 0.772 and 0.135 for one pursuer | Fix: a kill needs both seeds to agree, or else the answer is "not decided" and three more seeds run. The spread of 0.772 to 0.135 is not a spread of $W$: in seed 0 the last evader of the pool leaves the box in 0.56 of the episodes (log `00_pool_1v1`). |

### A. The top question

| point | the rejection | my answer |
|---|---|---|
| not new | Li et al. 2026 set a learned team against one learned pursuer. Janosov et al. 2017 show the whole pattern with hand rules. Gavin and Bronz 2026 write that a pursuer who tries alone usually fails. The score is the attack of Gleave et al. 2020 | True for each piece. No fix is needed: the claim is the four pieces together, under an evader that adapts. The paper must say this in its first lines. |
| already done | No paper did the whole claim. The nearest is Li et al. 2026: "The results first establish that multi-agent cooperation is prerequisite" | Holds. |
| the proof lacks | 0.80 for three against 0.50 for one is what three tries with no teamwork give: the formula turns 0.50 into 0.875. So the claim rests on the copies alone. Copies with a cut input never saw a mate, so they can lose by crashes. The game is one of six | Fix: the claim changes. The team must be above the copies **and** above the formula line. The copies fly in two forms, with and without collisions. The paper reports each game, and it picks its game on two seeds and confirms it on new seeds. |
| missing baseline | The formula line. Copies with a plain avoidance rule on top. A second, stronger attacker, for example a plan search | Fix: all three go into the plan. The line is free. The avoidance rule and the plan search for the evader are new scripts. |
| the kill test is weak | It passes with no teamwork, because it has no control group. It passes when no one can: 0.35 against 0.05. It needs only one of three boxes. It fails for a wrong reason if the new evaders are weak at 5e8 steps | Fix: three rules in place of one. A box is dead if $W$ of the team is under 0.50, or $W$ of one is above 0.50, or the team is less than 0.10 above the copies. The attacker check comes first. |
| verdict | weak reject: the headline numbers do not go past what presence alone gives | Survives with the fixes. |

### B. The map

| point | the rejection | my answer |
|---|---|---|
| not new | Tsutsui et al. 2024 map 1, 2 and 3 learned predators over three speeds. Li et al. 2026 sweep the evader speed. That the theory does not fit players with inertia is known from Janosov et al. 2017 | True. The new part is only the best response and the drone dynamics. |
| already done | Tsutsui et al. 2024, with point masses: "that there is little benefit of cooperation among multiple predators in the fast and equal conditions." | Holds. |
| the proof lacks | Nine cells and no axis for the time limit. Nine cells cannot place a border. "The theory puts the borders in the wrong place" attacks a theory that never spoke of quadrotors. No run gives the reason for a border. The weak drone changes more than the top speed | No fix at this cost. A finer grid costs three times more. A reason for each border needs a model that we do not have. The weak drone changes thrust and drag together (`defaults.md`): a fix is to change the drag alone. |
| missing baseline | A theory with limits on acceleration. A plain reach bound before any training. The hand rules of Janosov et al. 2017 at each cell | The reach bound is cheap. The hand rules are new code. The nearest theory paper is not read (part 2). |
| the kill test is weak | It tests three boxes at one speed ratio. Noise passes its bar of 0.10. It can die though a map exists along the speed axis | No cheap fix: a fair kill test of B is a third of B. |
| verdict | reject: a sweep with no mechanism | ✗ Does not survive as a paper. The box axis stays as one figure of A. |

### C. The second look

| point | the rejection | my answer |
|---|---|---|
| not new | Gleave et al. 2020 showed it at ICLR. Kalanther et al. 2025 show it for two UAVs. Gavin and Bronz 2026 show it in their own table: their pursuers with no self-play catch 43.9 % of one evader and 3.5 % of another. A best response does at least as well as any pool evader by definition | True, and no fix exists. The fall is not a finding. Only its size by team size is, and that is A. |
| already done | Kalanther et al. 2025, in a grid world: "degenerates whenever it faces an opponent on which it is not trained on." | Holds. |
| the proof lacks | It attacks no published policy: the teams are our own. Gavin and Bronz hold the evader in an inner volume, and our game does not. The plan search refutes our own pursuer and no claim in print | True. A fix is to train their method to its printed 88.4 % first. Their code: not checked. |
| missing baseline | The method of Gavin and Bronz 2026, trained first and attacked after. The same attack on FRPN. The defence of Gleave et al. 2020 | The attack on FRPN is cheap, and it goes into A. |
| the kill test is weak | With a perfect trainer the test always passes. So it tests the trainer, not the claim | True, and no fix exists. This run is the attacker check of A. |
| verdict | reject: known since 2020, and shown only on our own policies | ✗ Does not survive. Its attack becomes the method of A. |

### D. The method

| point | the rejection | my answer |
|---|---|---|
| not new | FXP trains one main policy and best responses to its older versions. League training has the same loop. Gleave et al. 2020 name it as future work. Rudolph et al. 2026 and Tang et al. 2026 find that plain training does as well | True, and no fix exists. |
| already done | FXP: "The counter policies are learned against past versions of main policy." | Holds. |
| the proof lacks | $W$ is measured with the recipe that made the training opponents. A team can become hard to learn against and not hard to beat. One round shows no end state | Fix in part: the second attacker of another kind, and the win rate against the old pool in each round. |
| missing baseline | FXP itself. The pool run with the same extra steps and no new evaders. The defence of Gleave et al. 2020 | Fix: all three are possible. They do not make the method new. |
| the kill test is weak | Gleave et al. 2020 ran this test: a new adversary still beat the defended agent. Here the team also gets extra steps that no control run gets | Fix: a control run with the same steps. One round can still be too short. |
| verdict | reject: FXP, or the exploiter of league training, in a new domain | ✗ Does not survive. If the team of A falls, one section of A can try this as its positive part. |

### E. Presence or teamwork

| point | the rejection | my answer |
|---|---|---|
| not new | Hayoun and Shima 2017 prove that the gain of a second strong pursuer comes from presence. Barton et al. 2018 find almost no more teamwork in learned predators than in scripted chasers. Tsutsui et al. 2024 find little gain at equal and fast speeds | True in theory and in simple worlds. Not shown with drones and with copies of a learned pursuer. |
| already done | Barton et al. 2018: "very little difference, in terms of causal influence, between MADDPG-equipped predators and naive Chasers." | Holds. |
| the proof lacks | The claim is a "no". A "no" needs a test of equivalence, and 5 seeds do not give it. A "no" can mean that the trainer did not find teamwork. Our own flights speak against it: with a wrong view of its mates the team falls from 0.895 to 0.60 to 0.74 | Fix in part: 10 seeds and a margin set before the runs. No fix exists for "the trainer did not find it": a "no" stays tied to our trainer. A plan search for three pursuers gives an upper line. |
| missing baseline | An upper line for teamwork. The game where teamwork must pay, with slower pursuers. The formula line | Fix: the plan search, the weak drone for the pursuers, and the line. All three are in A. |
| the kill test is weak | One noisy seed saves it. It lives on the floor, when the team and the copies both fall near zero. It lives on the ceiling too | Fix: E counts only in a game where $W$ of the team is between 0.30 and 0.90, and both seeds must agree. |
| verdict | weak reject: a "no" with no power, in games that the authors pick | Survives only inside A. A and E are one study with two possible results: the team beats the copies, or it does not. |

### The hardest and the easiest, by the reviewer

- **Hardest to reject: A.** It has a number as its bar, its own control group, and a mix that
  no paper of the map has. A reviewer must attack the strength of $W$ and the single game.
- **Easiest to reject: C.** Its main claim is true by definition with a perfect trainer.
