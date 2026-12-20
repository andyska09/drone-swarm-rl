# The central policy with attention (version B)

One network flies the three pursuers. One pass reads all three pursuers and gives all 12
action values.

## Input

One token for each pursuer, 24 values:

| part | content | size | frame |
|---|---|---|---|
| own state | position (3), velocity (3), attitude as a rotation matrix (9), turn rate (3) | 18 | box axes. The turn rate is in the body frame |
| evader | position (3) and velocity (3) of the evader, relative to the pursuer | 6 | body frame of the pursuer |

- The inputs are not scaled (`normalize_obs=false`).
- The position is taken as the simulator gives it.
- The tokens have no order, and nothing is sorted. Token $i$ gives the actions of pursuer $i$.
- The evader has no token of its own.

## Network

| step | layer | output |
|---|---|---|
| 1 | embedding: one linear layer with tanh, and then a LayerNorm, 24 → 128 | 3 × 128 |
| 2 | one self-attention layer with 1 head | 3 × 128 |
| 3 | residual: the token of step 1 is added | 3 × 128 |
| 4 | MLP: 128 → 256 → 256 → 4, with tanh between the layers | 3 × 4 |

The embedding and the MLP have one set of weights each. They work on each token alone.
Only step 2 mixes the tokens.

$$
x_i = \operatorname{LayerNorm}\big(\tanh(W_e\, s_i + b_e)\big)
$$

$$
q_i = W_Q\, x_i + b_Q, \qquad k_j = W_K\, x_j + b_K, \qquad v_j = W_V\, x_j + b_V
$$

$$
\alpha_{ij} = \operatorname{softmax}_j \left( \frac{q_i \cdot k_j}{\sqrt{128}} \right), \qquad z_i = x_i + \sum_{j=1}^{3} \alpha_{ij}\, v_j
$$

$$
\mu_i = \operatorname{MLP}(z_i)
$$

- $W_Q$, $W_K$ and $W_V$ are linear layers of 128 → 128, each with a bias.
- Each token reads all three tokens, also itself.
- The LayerNorm comes after the tanh of the embedding. It has a learned scale and bias,
  as in the Geles code.
- This is the only LayerNorm. The network has no feed-forward part inside the attention
  layer and no memory.

## Output

- $\mu_i$ holds the means of the 4 action values of pursuer $i$: the thrust and three turn
  rates. The network gives 12 values.
- The pursuers share 4 learned stds, as in the central MLP that it replaces.

## Size

| part | weights |
|---|---|
| embedding | 3,200 |
| LayerNorm | 256 |
| $W_Q$, $W_K$, $W_V$ | 49,536 |
| MLP | 99,844 |
| stds | 4 |
| sum | 152,840 |

The decentralized policy has 78,344 weights. The central MLP that it replaces had 701,968.

## Training

- The critic and the PPO update do not change. Each pursuer has its own advantage.
- The settings are those of the runs that it is compared with: `lr=1.25e-4`,
  `adaptive_lr=false`, `normalize_obs=false`, `ent_coef=0.001`, `gamma=0.995`,
  `clip_eps=0.1`, `num_steps=128`.

## First test

- The APF evader: `--task chase --preset apf_3v1 --steps 5e8`, seeds 0 and 1.
- The numbers to read are the catch (`caught_e`) and the share of episodes where pursuers
  hit each other (`coll_pp`).
- The decentralized policy has a catch of 0.953 and a `coll_pp` of 0.045
  ([11_ent_easy](research/notes/experiment_logs/chase_3v1/11_ent_easy.md)). The central
  MLP caught 0.84 and 0.88 in training, in runs `01` and `06` of
  [chase_3v1_central/](research/notes/experiment_logs/chase_3v1_central/). Both ran before
  the sort came in.
- If it does not learn: try a LayerNorm on the attention output first, as our
  decentralized attention network has it. Then tune the learning rate once.

## In the code

- **The switch:** `central_policy=pursuer` means this network. It replaces the MLP on the
  joined inputs, and there is no new setting. The networks of the older central runs do
  not load with the new code.
- **`net=attention` stays as it is.** It is the decentralized network with learned queries,
  and it also changes the critic and the network of the evader.
- **The attention layer** is written by hand, as in the formulas above: three linear
  layers, and no linear layer after the weighted sum.

## Source

- The idea: [study.md](study.md), section 4. The study proposes version A, with 4 tokens
  and 2 layers.
- The LayerNorm after the embedding: the code of Geles et al. 2026 (`uzh-rpg/marl-racing`,
  `python/src/models/marl/custom_perceiver.py`, lines 14 to 16).
- The picture: "Central policy explained", https://claude.ai/artifact/5RcQk9CqMbqaa3LtuJeUXj
