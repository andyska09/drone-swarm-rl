import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jnp

from swarm import envs
from swarm.learn import config, ppo, vecenv


def train(updates, seed=0, **overrides):
    cfg = config.TrainConfig(
        task="circle_swap",
        preset="pair",
        seed=seed,
        num_envs=128,
        num_steps=32,
        total_timesteps=300_000,
        num_minibatches=4,
        **overrides,
    )
    env, env_params = envs.make(cfg.task, cfg.preset)
    env_params = env_params.replace(max_steps=100)
    init, update = ppo.make(cfg, env, env_params)

    carry = init(jax.random.PRNGKey(cfg.seed))
    history = []
    for _ in range(updates):
        carry, metrics = update(*carry)
        history.append(metrics)
    return history


def test_same_seed_same_numbers():
    a, b = train(3), train(3)
    assert [float(m["policy_loss"]) for m in a] == [float(m["policy_loss"]) for m in b]


def test_metrics_carry_the_env_measurements():
    metrics = train(1)[0]
    assert "distance" in metrics, "an info scalar the env declared did not reach the metrics"
    assert set(metrics) >= {"return", "ep_length", "explained_var", "approx_kl"}


def test_no_gradient_reaches_the_input_scale():
    x = jnp.array([1.0, -2.0, 0.5])
    grad = jax.grad(lambda scale: vecenv.normalized(scale, x).sum())(vecenv.normalizer(3))
    assert all(bool(jnp.all(g == 0.0)) for g in jax.tree.leaves(grad))


def test_an_update_that_cannot_move_measures_no_policy_change():
    metrics = train(1, lr=0.0)[0]
    assert abs(float(metrics["approx_kl"])) < 1e-6


def test_metrics_split_by_role_and_leave_out_undefined_episodes():
    info = {
        "ep_length": jnp.array([10, 20]),
        "ep_return": jnp.array([[1.0, 3.0, -2.0], [5.0, 7.0, -6.0]]),
        "end": {
            "caught": jnp.array([1.0, 0.0]),
            "offset": jnp.array([[0.5, 0.7, 0.0], [jnp.nan, jnp.nan, 0.0]]),
        },
        "step": {},
    }
    slices = envs.role_slices(("pursuer", "pursuer", "evader"))
    metrics = ppo.episode_metrics(info, jnp.ones(2), jnp.ones(2), slices, lead=1)

    assert set(metrics) == {
        "ep_length",
        "return_p",
        "return_e",
        "caught",
        "offset_p",
        "offset_e",
    }
    assert float(metrics["return_p"]) == 4.0 and float(metrics["return_e"]) == -4.0
    assert float(metrics["caught"]) == 0.5
    assert jnp.isclose(metrics["offset_p"], 0.6), "the NaN episode counted"
    assert float(metrics["offset_e"]) == 0.0


def test_a_frozen_role_does_not_move():
    cfg = config.TrainConfig(
        task="chase",
        preset="default",
        num_envs=64,
        num_steps=32,
        total_timesteps=100_000,
        num_minibatches=4,
    )
    env, env_params = envs.make("chase", "default")
    env_params = env_params.replace(max_steps=100)

    init, update = ppo.make(cfg, env, env_params)
    ts, learner = init(jax.random.PRNGKey(0))
    assert set(ts) == {"pursuer", "evader"}

    for side, rival in (("pursuer", "evader"), ("evader", "pursuer")):
        before = jax.tree.map(jnp.copy, {r: t.params for r, t in ts.items()})
        (ts, learner), _ = update(ts, learner.replace(train={side: True, rival: False}))
        after = {r: t.params for r, t in ts.items()}

        moved = jax.tree.map(lambda a, b: bool(jnp.any(a != b)), before, after)
        assert not any(jax.tree.leaves(moved[rival])), f"the frozen {rival} took a step"
        assert any(jax.tree.leaves(moved[side])), f"the trained {side} did not move"


def pursuers_3v1(central_policy):
    cfg = config.TrainConfig(task="chase", preset="3v1", num_envs=64, central_policy=central_policy)
    env, env_params = envs.make(cfg.task, cfg.preset)
    ts, learner = ppo.make(cfg, env, env_params)[0](jax.random.PRNGKey(0))
    actor = ppo.make_actor(ppo.make_net(cfg, env)[0], envs.role_slices(env_params.roles))
    weights = {role: t.params for role, t in ts.items()}
    return env, env_params, learner, weights, lambda obs: actor(weights, obs)[0]


def mate_reacts(central_policy):
    *_, learner, _, means = pursuers_3v1(central_policy)
    obs = learner.obs
    pushed = obs.replace(
        actor={**obs.actor, "pursuer": obs.actor["pursuer"].at[:, 0].add(1.0)},
        world=obs.world.at[:, 0].add(1.0),
    )
    return bool(jnp.any(means(obs)[:, 1] != means(pushed)[:, 1]))


def test_only_a_central_policy_reads_the_input_of_a_mate():
    assert mate_reacts("pursuer"), "the central policy did not read the input of a mate"
    assert not mate_reacts(""), "a decentralized policy read the input of a mate"


def test_the_central_policy_has_the_size_of_its_spec():
    *_, weights, _ = pursuers_3v1("pursuer")
    assert sum(x.size for x in jax.tree.leaves(weights["pursuer"]["actor"]["params"])) == 152_840


def test_a_swap_of_two_pursuers_swaps_their_central_actions():
    env, env_params, learner, _, means = pursuers_3v1("pursuer")
    see = jax.vmap(lambda state: env.get_obs(state, env_params))
    state = learner.vec.env
    swap = jnp.array([1, 0, 2, 3])
    swapped = state.replace(drone=jax.tree.map(lambda x: x[:, swap], state.drone))
    before, after = means(see(state)), means(see(swapped))

    assert jnp.abs(before[:, 0] - before[:, 1]).max() > 1e-3, "two pursuers act the same, so a swap shows nothing"
    assert jnp.allclose(after[:, 0], before[:, 1], atol=1e-9), "the action of pursuer 1 did not move to pursuer 0"
    assert jnp.allclose(after[:, 1], before[:, 0], atol=1e-9), "the action of pursuer 0 did not move to pursuer 1"
    assert jnp.allclose(after[:, 2], before[:, 2], atol=1e-9), "the third pursuer changed its action"
