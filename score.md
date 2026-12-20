# The worst-case win rate

The score of one trained pursuer team. It says how often the team still wins against
evaders that trained only to beat it. Higher is better. A team can be one pursuer or three.

## New evaders

- The pursuers are frozen: their weights do not change.
- Each new evader trains alone against this one team.
- The task, the rewards and the learning settings are the same as in the training of the
  team.

| what | value | source |
|---|---|---|
| new evaders for each team | 5, with seeds 0 to 4 | Gleave 2020 |
| start | random weights | Gleave 2020 |
| training | 5e8 steps for each evader | ours |

## Test games

- The team plays 4096 games against each new evader, as that evader is at the end of its
  training.
- Both sides fly their mean action.
- The start states are the same for every team and every evader.

| the pursuers win | the evader wins | half a win to each side |
|---|---|---|
| a catch, or the evader crashes or leaves the box | the time runs out, a pursuer crashes or leaves the box, or two pursuers collide: one touches the other or its net | the evader fails at the same step as a pursuer fails or collides |

## Score

$w_k$ is the share of the 4096 games that the pursuers win against new evader $k$. The
score is the lowest of the five:

$$
W = \min_{k = 1, \dots, 5} w_k
$$

## Sources

- Timbers 2022 (arXiv 2004.09677): the idea, to train a new opponent against a frozen policy
- Gleave 2020 (arXiv 1905.10615): 5 new opponents, keep the strongest
- SACL 2024 (arXiv 2310.04796): the same idea with 3 predators against 1 prey
- VolleyBots 2025 (arXiv 2502.01932): the same idea with drone teams, scored by win rate
