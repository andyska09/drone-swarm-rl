# 3. What does the venue accept?

**The job:** find the bar of an A* machine-learning venue, from papers that passed it and from
their reviews. No venue is chosen. The study needs the level, not a date.

- Name the A* machine-learning venues that take this kind of work. Check the rank at the source.
- Take 6 to 10 accepted papers of these venues that are nearest to us. For each one: its claim
  in one sentence, and its proof: the tasks, the baselines, the seeds and the ablations.
- Read the public reviews of these papers. Write what the reviewers praised and what they
  attacked. Add two or three rejected papers, if their reviews are public.

**Raw material:** the pages of the venues, the public reviews on OpenReview, and the papers.

**Done when:** the table stands, and a list names the five things that a reviewer will demand
from a paper like ours.

## Result

The user made this part light on 2026-12-04: the bar is only a line to compare with. One agent
did the search. I checked each quote against its saved file (`scratch/gap_study/check_quotes.py`,
list `quotes_part3_final.tsv`), each review quote against the forum of its note
(`scratch/gap_study/review_where.txt`), and each rank against the saved page of the CORE portal
(`scratch/gap_study/core/`).

### The venues

The rank is from the newest list of the CORE portal, ICORE2026.

| venue | rank | takes this kind of work? |
|---|---|---|
| NeurIPS | A* | yes: VolleyBots 2025, a test bed for teams of drones |
| ICLR | A* | yes: Baker et al. 2020, Gleave et al. 2020, Rudolph et al. 2026 |
| ICML | A* | yes for a trained adversary against a frozen agent. A paper on drone teams there: not checked |
| AAAI | A* | yes: SACL 2024, predator and prey scored by exploitability |
| IJCAI | A* | yes for best-response scores: NSG-NFSP 2021 |
| ICRA | A* | yes: learned pursuit with many UAVs. It is a robotics venue |
| AAMAS | A | yes: Grupen et al. 2022. It was A* until CORE2023 |
| IROS | A | yes: learned drone flight |
| CoRL | not ranked | yes: Batra et al. 2021, teams of drones, also in simulation only |
| RSS | no row in ICORE2026 | learned drone flight |

So the A* machine-learning venues for this work are NeurIPS, ICLR, ICML, AAAI and IJCAI.

### Nine accepted papers

| paper | venue | claim | proof | quote |
|---|---|---|---|---|
| [VolleyBots](https://arxiv.org/abs/2502.01932) | NeurIPS 2025, data sets and benchmarks | a test bed of drone volleyball shows that the known methods fail when a task needs flight control and team play | 9 tasks, 14 baselines, 5 seeds, one real flight. Ablations: action space, reward | "outperform off-policy methods in single-agent tasks, but both approaches struggle" |
| [Zhang et al. 2025, HCSP](https://arxiv.org/abs/2505.04317) | CoRL 2025 | a self-play method in three stages learns drone volleyball of 3 against 3 and beats plain self-play | 1 task, 5 baselines, 3 seeds, simulation only. 4 ablations | "Our approach is currently limited to high-fidelity simulation, which cannot fully capture real-world" |
| [Batra et al. 2021](https://arxiv.org/abs/2109.07735) | CoRL 2021 | one policy for each drone flies a swarm of quadrotors and transfers to real drones | 4 tasks, 8 to 128 drones, 4 training runs, up to 8 real drones. Baselines are forms of its own network | "are zero-shot transferable to real quadrotors via large-scale multi-agent end-to-end" |
| [Wang et al. 2024, ViPER](https://proceedings.mlr.press/v270/wang25k.html) | CoRL 2024 | learned pursuers that must find every evader beat classical planners | 100 new maps, teams of 4 to 10, 2 baselines, 3 real drones. No seed count | "outperform state-of-the-art planners by a large margin" |
| [Lu et al. 2025, EPG](https://arxiv.org/abs/2511.00811) | NeurIPS 2025 | pursuers that train on many graphs against the exact best evader work on new graphs | pursuit on graphs with 2, 5 and 6 pursuers, 5 baselines, 10 new graphs. No seed count | "that our RL policies generalize well across graphs against the unexploitable DP opponent policies." |
| [McAleer et al. 2023, Team-PSRO](https://proceedings.neurips.cc/paper_files/paper/2023/hash/8e4ccc9ca6ae2225c4cbb7782ab48daf-Abstract-Conference.html) | NeurIPS 2023 | a best response of the whole team reaches the team equilibrium in small games and beats self-play in football | 3 games, 4 baselines, 3 seeds | "deep cooperative reinforcement learning beats self-play reinforcement learning in" |
| [Rudolph et al. 2026](https://arxiv.org/abs/2502.08938) | ICLR 2026 | with fair tuning, plain policy gradient matches the methods from game theory, scored by exact exploitability | 5 games, 4 baselines, 10 new seeds for the report, over 7000 runs | "NFSP, PSRO, ESCHER, and R-NaD fail to outperform the generic PG methods (MMD, PPO, PPG)." |
| [Gleave et al. 2020](https://arxiv.org/abs/1905.10615) | ICLR 2020 | an adversary that trains against a frozen self-play agent beats it | 4 games, 5 seeds for each adversary. Ablations: a blind victim, the body size | "Our adversarial policies reliably beat the victim" |
| [Baker et al. 2020](https://arxiv.org/abs/1909.07528) | ICLR 2020 | hide-and-seek between teams with self-play gives six phases of new strategy | 1 game with teams of 1 to 3, 5 transfer tests, 3 baselines, 3 seeds | "indicating that larger teams are able to divide labor and accomplish an objective" |

Two notes from these papers on the best-response score:

- It is a bound from one side. Gleave et al.: "Our attack provides some amount of testing by
  constructively lower-bounding the exploitability of a".
- It is hard to train. EPG: "the BR policies are generally hard to train in practice".

### What the reviewers said

| paper | decision | praised | attacked |
|---|---|---|---|
| [VolleyBots](https://openreview.net/forum?id=FRbNGgWqCX) | accept, 3 reviews | "Their zero-shot sim-to-real transfer also demonstrated the fidelity of their simulation environments." | "the conclusion confidence is undermined by the use of only three random seeds and an unclear hyper-parameter search space". "the intellectual surprise factor is low" |
| [Batra et al.](https://openreview.net/forum?id=ofioIEZvJRG) | accept, 3 reviews | "deploying a deep RL algorithm on board real quadrotors is a notable achievement and a clear contribution of the paper" | "they compare the proposed algorithm against variants of itself rather than other state-of-the-art algorithms" |
| [ViPER](https://openreview.net/forum?id=EPujQZWemk) | accept, 2 reviews | "Outperforms state-of-the-art non-learning planners by a significant margin" | "the application of pursuit-evasion appears to be a toy problem". "with the average results it is useful also to report the standard deviation" |
| [EPG](https://openreview.net/forum?id=z67on2D0j1) | accept, 4 reviews | "The experiments and ablation studies are thorough and insightful" | "Failing to report exploitability results leaves uncertainty about whether EPG policies are truly robust or merely performant against a fixed NE." |
| [Team-PSRO](https://openreview.net/forum?id=lCThtrJxoH) | accept, 4 reviews | "This paper is honest and humble with how much of their work is building upon preexisting work." | "Missing approximate exploitability curves of PSRO algorithms." "it's hard to understand what benefit of the team-like treatment applied here" |
| [Rudolph et al.](https://openreview.net/forum?id=vClBDezZUo) | accept, 3 reviews | "what is most impressive about the paper is the carefulness in the transparency of the comparison" | "My major concern about this paper is that the proposed hypothesis is not novel." |
| [Gleave et al.](https://openreview.net/forum?id=HJgEMpVFwB) | accept, 2 reviews | "This paper comes with many experiments supported by great demos" | "the more satisfying result would be the positive one that shows how to train DRL to be (more) robust under such attacks" |
| [Baker et al.](https://openreview.net/forum?id=SkxpxJBKwS) | accept, 3 reviews | "provide experimental evidence that relevant and complex skills and strategies can emerge from multi-agent RL competing scenarios" | "The majority of the paper presents essentially a case study of what happened during a single seed of policy training." |
| [SACL at NeurIPS 2023](https://openreview.net/forum?id=bA3iR0jQO9) | **reject**, 5 reviews. AAAI 2024 took it later | "The paper conducts extensive experiments on three different zero-sum environments" | "How many samples are used for each best response training? How reliable are these estimates?" |
| ["Benchmarking Multi-Agent Deep Reinforcement Learning Algorithms" at ICLR 2021](https://openreview.net/forum?id=t5lNr0Lw84H) | **reject**, 4 reviews | "the paper fills a gap in the literature regarding a fair and thorough comparison of algorithm" | "the experiments only include 3 runs, with large overlapping deviations, limiting the ability to make claims about any significant differences" |
| [CSE-ET at ICLR 2026](https://openreview.net/forum?id=iJPiyQGhWf), a team of UAVs that tracks an evading UAV | **withdrawn** after 3 reviews | "The key strength of this work lies in the combination of UAV dynamics, evasion modeling, communication graph Laplacians, and detailed propulsion energy models." | "This simplification confirms that the simulation does not capture the complex underactuated dynamics of real quadrotors". "Reviewers criticized the evader model as heuristic and arbitrary" |

A search on OpenReview returns only the notes that match its words. So a forum can hold more
reviews than the count here.

### The five things that a reviewer will demand

The order is the reading of the agent: first what decided a rejection, then what came up most.

1. **A new result, and the reason for it.** A known method in a new domain is not enough.
   CSE-ET: "the algorithmic contribution is viewed as a marginal variation of standard
   MAPPO/HAPPO architectures". Bansal et al. 2018: "The main issue with this paper is the lack
   of scientific analysis of the results".
2. **Strong baselines from outside, and controls that show what the team adds.** Batra et al.:
   "they compare the proposed algorithm against variants of itself rather than other
   state-of-the-art algorithms". Team-PSRO: "it's hard to understand what benefit of the
   team-like treatment applied here".
3. **Real statistics: many seeds, the spread, and a test.** A fast simulator takes away the
   excuse. VolleyBots: "since the VolleyBots environment executes rapidly, increasing the number
   of random seeds would strengthen the experimental results". The rejected ICLR 2021 paper:
   "the experiments only include 3 runs".
4. **A best-response score that one can believe.** Say how the best response trains, and show
   that it is strong. EPG: "Failing to report exploitability results leaves uncertainty".
   SACL: "How many samples are used for each best response training? How reliable are these
   estimates?"
5. **Proof that the simulator and the drone model are right,** with noise and disturbances,
   because there is no real flight. CSE-ET: "the simulation does not capture the complex
   underactuated dynamics of real quadrotors". JaxMARL: "It will be better to tell the readers
   by experiments that if they can directly replace the original environments and expect the
   same performance results."

### Not read

- The reviews of HCSP (CoRL 2025), and the decision notes of Rudolph et al. and Baker et al.
- No OpenReview entry came up for FXP, HOLA-Drone, "Multi-UAV Pursuit-Evasion with Online
  Planning" and the Dual Curriculum paper. So they have no reviews here.
- The pages of the forums themselves. The site guards them with a browser check.
