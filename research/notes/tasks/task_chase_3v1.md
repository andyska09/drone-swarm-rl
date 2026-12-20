# chase 3v1

Three pursuers chase one evader. Each pursuer carries a net under its body and catches
the evader with it. In the paths presets and the APF presets, a pilot flies the evader,
and only the pursuers learn. In `3v1` and `3v1_v8_a13`, both sides learn.

This spec covers the presets of `chase` with three pursuers. The presets with one pursuer
are in [chase 1v1](task_chase_1v1.md).

Log: [chase_3v1/](../experiment_logs/chase_3v1/), and before it
[chase_3v1_before/](../experiment_logs/chase_3v1_before/).

## Setup

- One drone has the role `evader`, and three drones have the role `pursuer`. Each role
  has its own policy, so the three pursuers share one.
- Each pursuer tries to catch the evader with its net. The evader tries to stay free
  until the time runs out.
- $e$ is the evader, and $p$ is a pursuer.

| what | value |
|---|---|
| step limit $T$ | 1000 steps (10 s) |

### The net

- Each pursuer carries a flat square net, 1.0 m on a side. The net hangs on a 0.4 m rope,
  straight down the body $z$ axis, and faces along the body $x$ axis.
- The centre of the net is $c_p = p_p - h R_p e_3$, with $h$ = 0.9 m.
- A drone $k$ touches the net of pursuer $p$ when its ball of radius 0.40 m meets the
  square. In the net frame, with $q = R_p^\top (p_k - p_p) + h e_3$, this is
  $\lvert q_x \rvert \le 0.40$ m, $\lvert q_y \rvert \le 0.5$ m and
  $\lvert q_z \rvert \le 0.5$ m.

## Start

- Each drone starts at a uniform point of the box, 2 m clear of every face:
  $p_i \sim U\left[c - (L/2 - 2\ \text{m}),\ c + (L/2 - 2\ \text{m})\right]$.
- Every two drones start at least 2 m apart: the first of 16 draws that meets this.
- If the paths pilot flies the evader, the evader starts on its path. Then the pursuers
  are drawn again by the same rules.
- The rest follows the default.

## Drone

Default.

## Observation

| input | content | size |
|---|---|---|
| actor | the default, with the sensed blocks of the role in each slot | $44 + 3s$ |
| critic | the default | $120 + 3s$ for a pursuer, 128 for the evader |

- Each drone sees every other drone, at any distance, so $K = 3$.
- Each slot of others also holds the sensed blocks of the role of drone $i$, after the
  role flag, in this order:

| block | content | size |
|---|---|---|
| attitude | $\operatorname{vec}(R_i^\top R_j)$, the attitude of drone $j$ in the body frame of drone $i$ | 9 |
| rpm | $n_{j,k} / n_{\max}$ for $k = 1, \dots, 4$, each motor speed of drone $j$ as a share of the top speed | 4 |

- $s$ is the size of the sensed blocks of the pursuers: 0, 9, 4 or 13. The preset sets
  them. The evader senses no block, so its actor input is 44 wide.

## Events

- **Capture:** the evader touches the net of a pursuer.
- **Fail:** a drone leaves the box. The drone dies. A fail at the floor is a crash, and a
  fail at a wall or the ceiling is an OOB.
- **coll_pp:** a pursuer touches another pursuer, or the net of one pursuer touches the
  other. Both pursuers die.
- **coll_pe:** a pursuer touches the evader. The episode goes on.
- **End:** the episode ends at a capture, at a death, or after $T$ steps. A capture is
  terminal for every drone. A death is terminal for the drones that died, and a
  truncation for the others. The step limit is a truncation.
- A capture wins over a death at the same step.

## Reward

$$
\begin{aligned}
r_p ={}& \lambda_{\text{prog}} \left( g_{p,t-1} - g_{p,t} \right) + \Delta t \left( - \lambda_{\text{PE}}\, [\text{coll\_pe}_p] - \lambda_{\text{cmd}} \lVert \omega^{\text{cmd}}_p \rVert \right) + \lambda_{\text{catch}}\, [\text{capture}] - \lambda_{\text{PP}}\, [\text{coll\_pp}_p] - \lambda_{\text{fail}}\, [\text{fail}_p] \\
r_e ={}& \Delta t \left( \lambda_{\text{step}} - \lambda_{\text{PE}}\, [\text{coll\_pe}_p \text{ for some } p] - \lambda_{\text{cmd}} \lVert \omega^{\text{cmd}}_e \rVert \right) - \lambda_{\text{catch}}\, [\text{capture}] - \lambda_{\text{fail}}\, [\text{fail}_e]
\end{aligned}
$$

- One capture pays $\lambda_{\text{catch}}$ to every pursuer. The evader pays it once.
- $g_p = \lVert p_e - c_p \rVert$ is the distance from the evader to the centre of the
  net of pursuer $p$, and $g_{p,t}$ is its value at the end of step $t$. So each pursuer
  earns $\lambda_{\text{prog}}$ for each metre that its own net closes on the evader.

| symbol | value | source |
|---|---|---|
| $\lambda_{\text{step}}$ | 4.0 | [Gavin & Bronz, Nv1](../literature/specs/gavin_bronz_2026.md), 0.04 per step |
| $\lambda_{\text{prog}}$ | 0.25 per m | [Roncero](../literature/specs/sanchez_roncero_2026.md) |
| $\lambda_{\text{PE}}$ | 10.0 | [Gavin & Bronz, Nv1](../literature/specs/gavin_bronz_2026.md), 0.1 per step |
| $\lambda_{\text{cmd}}$ | 0.02 per rad/s | [Gavin & Bronz, Nv1](../literature/specs/gavin_bronz_2026.md), 2e−4 per step |
| $\lambda_{\text{catch}}$ | 30.0 | ours |
| $\lambda_{\text{PP}}$ | 10.0 | [Gavin & Bronz, Nv1](../literature/specs/gavin_bronz_2026.md) |
| $\lambda_{\text{fail}}$ | 30.0 | [Gavin & Bronz, Nv1](../literature/specs/gavin_bronz_2026.md) |

## Metrics

| name | when | definition |
|---|---|---|
| `caught_e` | at the end | the episode ended in a capture |
| `fail_pe` | at the end | the evader failed, and at the same step a pursuer failed or had a coll_pp |
| `crash_p` | at the end | a pursuer crashed |
| `OOB_p` | at the end | a pursuer went OOB |
| `coll_pp` | at the end | the episode ended in a coll_pp |
| `crash_e` | at the end | the evader crashed |
| `OOB_e` | at the end | the evader went OOB |
| `time_to_catch` | at the end | the time of the capture, in s. Only captures count |
| `catch_offset` | at the end | at a capture, the distance from the middle of the net to the evader, in the net plane: $\min_p \lVert (q_y,\ q_z) \rVert$, with $q$ of the evader in the net frame of $p$ |
| `distance` | mean over the steps | $\min_p \lVert p_e - c_p \rVert$ |
| `coll_pe` | mean over the steps | the share of steps with a coll_pe for some $p$ |

The first seven metrics are the outcomes. Each episode gets exactly one: the first that
holds, in the order of the table, or else `time_limit`. These eight add up to 1.

## Presets

Every preset has the default box, with closed walls.

| preset | the pursuers sense | the evader in training |
|---|---|---|
| `3v1` | none | learns |
| `3v1_v8_a13` | none | learns |
| `paths_3v1` | none | paths |
| `paths_3v1_attitude` | attitude | paths |
| `paths_3v1_rpm` | rpm | paths |
| `paths_3v1_attitude_rpm` | attitude, rpm | paths |
| `paths_3v1_body` | none | paths |
| `paths_3v1_netpass` | none | paths |
| `apf_3v1` | none | APF |
| `apf_3v1_weak` | none | APF |
| `apf_x8_free_3v1` | none | free APF×8 |

In `paths_3v1_body`, a pursuer catches the evader with its body:

- A capture is a pursuer that touches the evader.
- A coll_pp is a pursuer that touches another pursuer.
- $\lambda_{\text{PE}}$ = 0, and $g_p = \lVert p_e - p_p \rVert$.
- `catch_offset` is NaN.

In `paths_3v1_netpass`, a coll_pp is a touch between the bodies of two pursuers.

In `apf_3v1_weak` and `3v1_v8_a13`, the pursuers fly the weak drone.

## Training

- In the paths presets and the APF presets, only the pursuers learn, against the pilot of
  the preset, in one phase. The network of the evader keeps its first weights and never
  flies. These runs use the values of the table.
- In `3v1` and `3v1_v8_a13`, with $G = 0$ generations, both sides learn at the same time,
  against each other. With $G > 0$, each side learns against a pool of frozen opponents,
  as below.

| setting, against a pilot | value |
|---|---|
| $\gamma$ | 0.995 |
| PPO clip | 0.1 |
| entropy weight | 0.003 |
| learning rate | 1.25e−4, constant |
| batch | 4096 environments × 128 steps per update |
| input scale | off |

### Pools

- The run splits into $G + 1$ phases with the same number of updates, one for each
  generation $k = 0, \dots, G$.
- A run can set the steps of phase 0. Then the other $G$ phases share the rest of the
  updates equally.
- In each phase both sides learn at the same time. Each side trains against the other
  side's pool as it was at the end of generation $k - 1$.
- Each side has its own environments, its own blocks and its own opponent mix.
- The step budget of a run counts the steps of both sides.
- At the end of a phase, each learner joins its own pool. A pool only grows.

| pool | first member | then |
|---|---|---|
| pursuers | FRPN | `pursuer_00`, `pursuer_01`, … |
| evaders | paths | `evader_00`, `evader_01`, … |

- Generation 0 starts both sides from random weights.
- Each phase keeps the learner's weights, optimizer state and learning rate. It sets the
  learner's std back to 1.0.
- Each phase starts new episodes. Each side keeps its reward scale from phase to phase.
- A frozen network flies its mean action. The learner sees its opponent only through the
  observation.
- Only the learner's drones enter the loss and change the reward scale.
- The learner's critic sees the action that the opponent flies.

### The opponent mix

Before each phase, the learner plays each member $j$ of the opposing pool for 600
episodes, as in eval. $w_j$ is the learner's win rate:

| the pursuers win | the evader wins | half a win to each side |
|---|---|---|
| `caught_e`, `crash_e`, `OOB_e` | `time_limit`, `crash_p`, `OOB_p`, `coll_pp` | `fail_pe` |

The weight of member $j$, in a pool of $M$ members:

$$
\mu_j = \frac{\gamma_h}{M} + (1 - \gamma_h) \frac{c_j^{\eta_h}}{\sum_l c_l^{\eta_h}}, \qquad c_j = 1 - w_j
$$

| symbol | value | source |
|---|---|---|
| $\gamma_h$ | 0.7 | [Roncero](../literature/specs/sanchez_roncero_2026.md) |
| $\eta_h$ | 2 | [Roncero](../literature/specs/sanchez_roncero_2026.md) |

- If every $c_j$ is 0, the second term is uniform.
- The environments of each side form 64 blocks of the same size. Member $j$ flies in $64\, \mu_j$
  blocks, rounded by the largest remainder. A block keeps its member for the whole phase.

### Central policy

- A run can fly the three pursuers with one central policy. The evader keeps its
  decentralized policy.
- The central policy reads one token $o_i$ for each pursuer $i$, in raw SI units:

| part | content | size |
|---|---|---|
| own state | $p_i$, $v_i$, $\operatorname{vec}(R_i)$ and $\omega_i$, as in the scene block of the critic input | 18 |
| evader | $R_i^\top (p_e - p_i)$ and $R_i^\top (v_e - v_i)$ | 6 |

- One pass of the network reads the three tokens and gives the 12 action values:

| step | layer | output |
|---|---|---|
| 1 | embedding: one linear layer with tanh, then a LayerNorm with a learned scale and bias | 3 × 128 |
| 2 | self-attention with one head: each token reads the three tokens | 3 × 128 |
| 3 | residual: the output of step 1 is added | 3 × 128 |
| 4 | MLP 2 × 256 with tanh, then one linear layer | 3 × 4 |

$$
y_i = \operatorname{LayerNorm}\big(\tanh(W_E\, o_i + b_E)\big)
$$

$$
\alpha_{ij} = \operatorname{softmax}_j \left( \frac{(W_Q\, y_i + b_Q) \cdot (W_K\, y_j + b_K)}{\sqrt{128}} \right), \qquad y'_i = y_i + \sum_{j=1}^{3} \alpha_{ij}\, (W_V\, y_j + b_V)
$$

$$
\bar a_i = \operatorname{MLP}(y'_i)
$$

- $W_Q$, $W_K$ and $W_V$ are linear layers of 128 → 128.
- The embedding and the MLP use the same weights for each token. Only the self-attention
  mixes the tokens.
- $\bar a_i$ is the mean of the action of pursuer $i$. The pursuers share the 4 learned
  stds.
- The critic and the PPO update are the default. So each pursuer has its own advantage,
  PPO ratio and entropy, over its own 4 action values.

## Evaluation

A role can be flown by its network, or by one of these pilots:

| pilot | role | what flies |
|---|---|---|
| cascade | any | the default cascade, to the reference point below |
| FRPN | pursuer | a guidance law that aims at where the evader will be |
| APF | evader | a potential field that pushes away from the pursuers and the walls |
| free APF×8 | evader | the APF with 8 times the push from the pursuers. Only the motors limit it |
| paths | evader | a hover, a circle or a figure-eight, drawn for each episode |

In the paths presets, the paths pilot flies the evader. In `apf_3v1` and `apf_3v1_weak`,
the APF pilot flies it, and in `apf_x8_free_3v1`, the free APF×8 pilot.

The reference points of the cascade:

- A pursuer aims at $p_e + h R_p e_3$, so that its net centre lands on the evader.
- The evader flies to a waypoint: a point up to 3 m from the evader in a random
  direction, kept 2 m inside the faces of the box. When the evader comes within 0.2 m of
  it, a new waypoint comes. Only the cascade evader uses the waypoint.

FRPN, APF and paths give a world acceleration, and the default acceleration chain flies
it. FRPN and APF first pass a speed limit: at most 20 m/s², and a speed gain up to
12 m/s.

### FRPN

$$
a_p = G \left( (1 - W) \frac{\Delta p + \Delta v\, t_{\text{go}}}{t_{\text{go}}^2} + W\, \Delta p \right), \qquad t_{\text{go}} = \frac{\lVert \Delta p \rVert}{\lVert \Delta v \rVert}
$$

$\Delta p = p_e + h R_p e_3 - p_p$ is the offset to the aim point, and
$\Delta v = v_e - v_p$.

| symbol | value | source |
|---|---|---|
| $G$ | 6.677 | [Němeček](../literature/specs/nemecek_2026.md) |
| $W$ | 0.337 | [Němeček](../literature/specs/nemecek_2026.md) |

### APF

$$
a_e = \phi \sum_p \frac{k_{\text{pur}} + b_{\text{pur}}\, \sigma_p}{d_{ep}^{\,e_{\text{pur}}}}\, \hat r_p + \sum_{f:\ g_f < r_{\text{wall}}} \left( k_{\text{wall}} + b_{\text{wall}}\, \nu_f \right) \left( \frac{1}{g_f} - \frac{1}{r_{\text{wall}}} \right)^{e_{\text{wall}}} \hat n_f
$$

- $\hat r_p$ is the unit vector from pursuer $p$ to the evader, and
  $\sigma_p = \max\left(0,\ (v_p - v_e) \cdot \hat r_p\right)$ is its closing speed.
- $f$ runs over the six faces of the box. $g_f$ is the gap from the evader to face $f$,
  $\hat n_f$ is the unit normal of $f$ into the box, and
  $\nu_f = \max\left(0,\ -\hat n_f \cdot v_e\right)$ is the speed toward $f$.
- A run can turn on the mean push. Then the evader divides the first sum by the number of
  pursuers, 3.

| symbol | value | source |
|---|---|---|
| $k_{\text{pur}}$, $b_{\text{pur}}$, $e_{\text{pur}}$ | 2.135, 1.370, 1.032 | [Němeček](../literature/specs/nemecek_2026.md) |
| $k_{\text{wall}}$, $b_{\text{wall}}$, $e_{\text{wall}}$ | 57.89, 29.71, 0.5652 | [Němeček](../literature/specs/nemecek_2026.md) |
| $r_{\text{wall}}$ | 9.997 m | [Němeček](../literature/specs/nemecek_2026.md) |
| $\phi$ | 1 for APF, 8 for free APF×8 | ours |

### Paths

At the start of each episode, the evader draws a path:

| what | value | source |
|---|---|---|
| shape | hover, circle or figure-eight, each with a chance of 1/3 | [Roncero](../literature/specs/sanchez_roncero_2026.md), the shapes |
| size $r$ | hover 0. Circle $U[4.8, 8.0]$ m. Figure-eight $U[3.6, 7.2]$ m | [Roncero](../literature/specs/sanchez_roncero_2026.md), 8 times larger |
| radii | $(r_x, r_y) = (\kappa_x r,\ \kappa_y r)$, with $\kappa_x, \kappa_y \sim U[0.85, 1.0]$ | |
| speed $V$ | $U[2.83, 5.66]$ m/s | [Roncero](../literature/specs/sanchez_roncero_2026.md), $\sqrt{8}$ times faster |
| turn rate | $\Omega = \pm V / \bar r$, with $\bar r = (r_x + r_y)/2$ and a random sign | |
| start angle $\theta_0$ | $U[0, 2\pi)$ | |
| centre $c_{\text{path}}$ | uniform, where the whole path is 2 m inside the faces of the box. The height is uniform too | |

With $\theta = \theta_0 + \Omega t$, the path point $x(t)$ is:

$$
\text{circle: } c_{\text{path}} + (r_x \cos\theta,\ r_y \sin\theta,\ 0), \qquad \text{figure-eight: } c_{\text{path}} + \left(r_x \sin\theta,\ \tfrac{1}{2} r_y \sin 2\theta,\ 0\right), \qquad \text{hover: } c_{\text{path}}
$$

- The evader starts on its path, with the velocity of the path.
- It follows the path point with $a_e = \ddot x + 4\, (x - p_e) + 4\, (\dot x - v_e)$.

### The win-rate matrix

After a pool run, every pursuer side plays every evader: FRPN, the cascade and the
pursuer pool, against paths, APF, the cascade and the evader pool. Each pair flies 1024
episodes, as in eval. The matrix keeps four shares for each pair: `caught_e`, `crash_e`,
`OOB_e` and `fail_pe`. Its graph shows the win rate of the pursuers in each cell.

### The worst-case win rate

After a pool run, on request, new evaders train against the pursuers of the last
generation. $W$ is the win rate of these pursuers against the strongest new evader.

| what | value | source |
|---|---|---|
| new evaders | 5, with seeds 0 to 4 | |
| start of each | random weights | |
| training of each | $5 \cdot 10^8$ steps | ours |
| test | 4096 episodes against each, as in eval | ours |

- The pursuers fly their mean action, and their weights stay as they are.
- Each new evader trains against these pursuers only, in one phase, with the task and the
  training values of the pool run.
- $w_k$ is the win rate of the pursuers against new evader $k$ after its training, by the
  table of the opponent mix.

$$
W = \min_{k = 1, \dots, 5} w_k
$$

- The score keeps $W$, each $w_k$ and the share of each end against each new evader.
- The replay stays for the two new evaders with the lowest $w_k$.
