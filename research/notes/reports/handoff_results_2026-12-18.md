# Results of 18 December 2026 that no other file holds

Two handoff files held these results. A run or a script measured each of them, but for
the two lines marked "not checked".

## Slow pool runs

The scripts are in `scratch/regret/`, and `scratch/` can be deleted at any time. The
runs are those of [chase_3v1_pool/](../experiment_logs/chase_3v1_pool/).

### The same exam

The last pursuers fly against the three `evader_13` of `02_pool_v8_a13`, 1024 episodes
each. One pursuer meets the evaders of the `1v1` runs, and three pursuers meet those of
the `3v1` runs. Each number is the mean win per seed. Scripts: `cross_long.py`,
`cross_04.py`, `cross_1v1_no_reset.py`, `cross_3v1_no_reset.py`.

| run | seeds 0, 1, 2 | mean |
|---|---|---|
| 1v1, `02_pool_v8_a13` | 0.003, 0.014, 0.008 | 0.01 |
| 1v1, `06_long_phases`, reset | 0.008, 0.012, 0.118 | 0.05 |
| 1v1, `06_long_phases`, no reset | 0.008, 0.020, 0.083 | 0.04 |
| 3v1, `02_pool_v8_a13`, reset | 0.009, 0.012, 0.073 | 0.03 |
| 3v1, `05_pool_v8_a13_no_reset` | | 0.02 |
| 3v1, `04_long_phase_0`, reset | 0.021, 0.025, 0.057 | 0.03 |
| 3v1, `04_long_phase_0`, no reset | 0.259, 0.073, 0.144 | 0.16 |
| 3v1, `06_long_phases`, reset | 0.052, 0.018, 0.039 | 0.04 |
| 3v1, `06_long_phases`, no reset | 0.072, 0.044, 0.043 | 0.05 |

### The std in `06_long_phases`

The std at the end of each phase. Script: `std_06.py`.

- With the reset, the pursuers end at 0.27 to 0.60. The evader ends at about 0.8 in 1v1
  and 2.2 to 2.4 in 3v1.
- With no reset, the std of the pursuers falls to 0.13 to 0.17. The std of the evader
  grows to 1.4 to 2.5 in 1v1 and to 19 to 23 in 3v1.

### The steps

- A default phase is 5e7 steps for each side. A phase of `06_long_phases` is 3.5e8.
- In the last phase of `06_long_phases`, the newest evader gets about 25 to 47 % of the
  environments of the pursuers (`hedge.csv`). That is about 1e8 steps.
- New pursuers against one frozen evader first win more than 0.5 in training after 1.7e8
  to 9.9e8 steps. One run of 18 never does (`frozen_curve_all.py`).

### The speed against APF

Each cell is the step where the catch in training first reaches the value. Script:
`apf_speed.py`.

| setup | catch 0.5 | catch 0.8 |
|---|---|---|
| full drone, 1 pursuer | 4e7 | 5e7 |
| full drone, 3 decentralized | 8e7 | 1.5e8 to 1.8e8 |
| full drone, 3 central | 2.1e8 to 3.2e8 | 3.1e8 to 3.5e8, one seed never |
| weak drone, 1 pursuer | 3.1e8 to 4.0e8 | 7.2e8 to 8.6e8 |
| weak drone, 3 decentralized | 2.7e8 to 2.9e8 | 4.9e8 to 5.6e8 |
| weak, mean push, `apf_r_wall` 2.5 m, 3 decentralized | 7.0e8 to 8.6e8 | never in 1e9 |

### The clip rate

The clip rate of PPO for the pursuers. Script: `clip_rate.py`.

| policy | `clipfrac_p` | `approx_kl_p` |
|---|---|---|
| decentralized | 0.05 | 0.0011 |
| central, one ratio for all 12 actions (`01`, `03`) | 0.25 | 0.0042 |
| central, own ratio for each pursuer (`06`, `08`) | 0.12 | 0.0021 |

## The central MLP

All were measured on the Mac in memory. No script was kept. The central runs `01` to
`08` are those of [chase_3v1_central/](../experiment_logs/chase_3v1_central/). They have
the central network before the attention, an MLP of 2 × 768 on the joined inputs.

### Cross-play

The last pursuers (`pursuer_13`) of each run against the last evader (`evader_13`) of
each run. 512 episodes per pair, with `pool.matches(cfg, env, env_params, 512)` and the
eval env of `08` seed 0. Each number is `caught_e`. Brackets mark the run's own evader.
Decentralized `01` is `steps1.4e9` of `01_pool_steps`, with 1.4e9 steps. Decentralized
`05` has 2.8e9 steps.

| pursuers ↓ / evader → | `01` s0 | `01` s1 | `05` s0 | `05` s1 | `06` s0 | `06` s1 | `07` s0 | `07` s1 | `08` s0 | `08` s1 | mean, other evaders |
|---|---|---|---|---|---|---|---|---|---|---|---|
| decentralized `01` s0 | (0.71) | 0.83 | 0.86 | 0.53 | 0.78 | 0.37 | 0.25 | 0.72 | 0.85 | 0.11 | 0.59 |
| decentralized `01` s1 | 0.42 | (0.59) | 0.83 | 0.10 | 0.84 | 0.28 | 0.47 | 0.42 | 0.91 | 0.19 | 0.50 |
| decentralized `05` s0 | 0.24 | 0.33 | (0.29) | 0.44 | 0.65 | 0.84 | 0.92 | 0.55 | 0.65 | 0.96 | 0.62 |
| decentralized `05` s1 | 0.32 | 0.38 | 0.26 | (0.48) | 0.67 | 0.93 | 0.85 | 0.55 | 0.60 | 0.94 | 0.61 |
| central `06` s0 | 0.20 | 0.25 | 0.57 | 0.09 | (0.40) | 0.11 | 0.15 | 0.24 | 0.46 | 0.20 | 0.25 |
| central `06` s1 | 0.04 | 0.13 | 0.05 | 0.12 | 0.22 | (0.56) | 0.21 | 0.02 | 0.20 | 0.20 | 0.13 |
| central `07` s0 | 0.04 | 0.10 | 0.10 | 0.06 | 0.18 | 0.93 | (0.76) | 0.05 | 0.14 | 0.94 | 0.28 |
| central `07` s1 | 0.24 | 0.31 | 0.60 | 0.19 | 0.79 | 0.16 | 0.23 | (0.35) | 0.75 | 0.24 | 0.39 |
| central sorted `08` s0 | 0.18 | 0.38 | 0.71 | 0.21 | 0.89 | 0.09 | 0.23 | 0.19 | (0.53) | 0.11 | 0.33 |
| central sorted `08` s1 | 0.10 | 0.08 | 0.14 | 0.15 | 0.13 | 0.91 | 0.53 | 0.06 | 0.19 | (0.87) | 0.25 |

- Not checked, from another chat: on four frozen evaders from `05` and `07`, the central
  policy catches 0.273 and the decentralized one 0.525.

### Who makes the catch

The share of the catches of pursuers 1 / 2 / 3. The catching pursuer is the one with the
smallest `catch_gap` at the last step. 384 episodes, key 7.

| run | evader | seed 0 | seed 1 |
|---|---|---|---|
| decentralized `11_ent_easy` | APF | 0.33 / 0.35 / 0.32 | 0.34 / 0.27 / 0.39 |
| decentralized `05` | own last | 0.34 / 0.30 / 0.36 | 0.28 / 0.34 / 0.37 |
| central `06` | APF | 0.87 / 0.02 / 0.11 | 0.01 / 0.00 / 0.99 |
| central `06` | own last | 0.74 / 0.07 / 0.19 | 0.02 / 0.08 / 0.90 |
| central `07` | `paths` | 0.03 / 0.03 / 0.94 | 0.01 / 0.96 / 0.03 |
| central `07` | own last | 0.19 / 0.48 / 0.33 | 0.44 / 0.19 / 0.37 |
| central sorted `08` | `paths` | 0.34 / 0.32 / 0.35 | 0.37 / 0.29 / 0.33 |
| central sorted `08` | own last | 0.32 / 0.34 / 0.33 | 0.33 / 0.34 / 0.33 |

### Swapping the drones

- In `06`, the same situation with the drones in other places changed the actions about
  as much as two unrelated situations.
- With the sort, the actions of an untrained network did not change at all, in all 6
  orders.
- Not checked, from another chat: when two pursuers swap places in the sorted order, the
  median command changes by 0.476. With the old order kept, it changes by 0.046.

### Learning against APF

The catch in training, mean of 2 seeds.

| steps | decentralized `11_ent_easy` | central `01`, sum of the advantages | central `06`, own advantage |
|---|---|---|---|
| 1e8 | 0.59 | 0.18 | 0.32 |
| 2e8 | 0.87 | 0.37 | 0.57 |
| 3e8 | 0.93 | 0.58 | 0.74 |
| 5e8 | 0.95 | 0.84 | 0.88 |

### Sizes and times

- Weights of the policy: decentralized 78,344, central MLP 701,968.
- RCI, with the eval and the matrix: central APF with 5e8 steps, about 17 minutes.
  Central pool with 1.4e9 steps, 54 to 59 minutes. Central pool with 2.8e9 steps, about
  1 h 28 min.
