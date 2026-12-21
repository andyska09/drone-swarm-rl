import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from swarm import envs
from swarm.interp import flight, network
from swarm.learn import config, evaluate, ppo, rundir, runner

EPISODES = 8
STEPS = 60


def shaken(params, key):
    leaves, tree = jax.tree.flatten(params["actor"]["params"])
    noisy = [x + 0.05 * jax.random.normal(k, x.shape) for x, k in zip(leaves, jax.random.split(key, len(leaves)))]
    return {**params, "actor": {**params["actor"], "params": jax.tree.unflatten(tree, noisy)}}


def team(**overrides):
    cfg = config.TrainConfig(task="chase", preset="3v1", num_envs=8, num_steps=8, num_minibatches=2, **overrides)
    env, params = envs.make(cfg.task, cfg.preset)
    ts, learner = ppo.make(cfg, env, params)[0](jax.random.PRNGKey(0))
    weights = {r: shaken(t.params, jax.random.PRNGKey(i)) for i, (r, t) in enumerate(ts.items())}
    return cfg, env, params, weights, learner.obs


def saved(path, cfg, params, weights):
    path.mkdir()
    runner.write_config(path, cfg, params.replace(max_steps=STEPS))
    with (path / "latest.pkl").open("wb") as f:
        pickle.dump({"update": 0, "params": jax.device_get(weights)}, f)
    return path


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    cfg, _, params, weights, _ = team(central_policy="pursuer")
    return saved(tmp_path_factory.mktemp("central") / "run", cfg, params, weights)


@pytest.fixture(scope="module")
def base(run):
    return flight.flyer(run)(flight.keys(EPISODES))


def eval_flight(run, seats):
    cfg = rundir.load_config(run)
    env, params = evaluate.eval_env(run)
    act, start, _ = evaluate.make_policy(cfg, env, params, run, "latest", seats)
    drone, _, action, _, _, live = jax.jit(jax.vmap(lambda k: evaluate.rollout(k, env, params, act, start)))(
        flight.keys(EPISODES)
    )
    return drone, action, live


@pytest.mark.parametrize("overrides", [{}, {"central_layernorm": False}, {"activation": "relu"}])
def test_the_network_copy_acts_as_the_central_network(overrides):
    cfg, env, params, weights, obs = team(central_policy="pursuer", **overrides)
    actor = weights["pursuer"]["actor"]
    tokens = ppo.team_tokens(obs, "pursuer", envs.role_slices(params.roles)["pursuer"])
    real, _ = ppo.team_net(ppo.make_net(cfg, env)[0]).apply(actor, tokens)
    mean, alpha = network.forward(actor, tokens, cfg.activation)

    assert jnp.abs(real).max() > 0.1, "the actions are near zero, so the comparison shows nothing"
    np.testing.assert_allclose(mean, real, atol=1e-9)
    np.testing.assert_allclose(alpha.sum(-1), 1.0, atol=1e-12)


def test_a_cut_pursuer_does_not_read_its_mates():
    cfg, _, params, weights, obs = team(central_policy="pursuer")
    actor = weights["pursuer"]["actor"]
    tokens = ppo.team_tokens(obs, "pursuer", envs.role_slices(params.roles)["pursuer"])
    moved = tokens.at[:, 1].add(1.0)

    def first(mix):
        return [network.forward(actor, t, cfg.activation, mix)[0][:, 0] for t in (tokens, moved)]

    learned, cut = first(None), first(network.only_self)
    assert jnp.abs(learned[0] - learned[1]).max() > 1e-3, "the mate changes nothing, so the cut shows nothing"
    np.testing.assert_allclose(cut[0], cut[1], atol=1e-12)


def test_a_flight_is_the_flight_of_eval(run, base):
    drone, action, live = eval_flight(run, {})

    np.testing.assert_array_equal(base["ep_length"], live.sum(1))
    np.testing.assert_allclose(base["x"][:, 1:], drone.x, atol=1e-9)
    np.testing.assert_allclose(base["action"], action, atol=1e-9)
    assert base["alpha"].shape == (EPISODES, STEPS, 3, 3)
    assert base["time_limit"].dtype == bool and base["x"].shape[1] == STEPS + 1


def test_a_decentralized_team_and_a_pilot_fly_as_in_eval(tmp_path):
    cfg, _, params, weights, _ = team()
    run = saved(tmp_path / "run", cfg, params, weights)
    drone, action, _ = eval_flight(run, {"evader": "cascade"})
    out = flight.flyer(run, cast={"evader": "cascade"})(flight.keys(EPISODES))

    np.testing.assert_allclose(out["x"][:, 1:], drone.x, atol=1e-9)
    np.testing.assert_allclose(out["action"], action, atol=1e-9)
    assert "alpha" not in out, "a team with no attention gave attention weights"


def test_hooks_that_change_nothing_give_the_same_flight(run, base):
    out = flight.flyer(
        run,
        cast={"pursuer": "latest.pkl"},
        see={
            "pursuer": lambda tokens, now: jnp.broadcast_to(tokens, (3,) + tokens.shape),
            "evader": lambda obs, now: obs,
        },
        mix=lambda alpha, now: alpha,
        act=lambda action, now: action,
    )(flight.keys(EPISODES))

    np.testing.assert_allclose(out["x"], base["x"], atol=1e-9)
    np.testing.assert_allclose(out["alpha"], base["alpha"], atol=1e-9)


def test_what_a_role_sees_and_the_cut_change_its_action(run, base):
    out = flight.flyer(run, see={"evader": lambda obs, now: jnp.zeros_like(obs)}, mix=network.only_self)(
        flight.keys(EPISODES)
    )
    change = np.abs(out["action"][:, 0] - base["action"][:, 0]).max(-1)

    assert (change[:, :3].max(1) > 1e-3).all(), "the cut did not change the first action of the pursuers"
    assert (change[:, 3] > 1e-3).all(), "the evader flew the same with nothing to see"
    np.testing.assert_allclose(out["alpha"][:, 0], base["alpha"][:, 0], atol=1e-9)


def test_start_memory_action_and_record_reach_the_flight(run):
    shift = jnp.arange(EPISODES) / EPISODES

    def lifted(state, aux):
        return state.replace(drone=state.drone.replace(x=state.drone.x.at[:, 2].set(5.0 + aux)))

    out = flight.flyer(
        run,
        start=lifted,
        memory=lambda state, aux: jnp.zeros((), jnp.int32),
        remember=lambda held, now: held + 1,
        act=lambda action, now: jnp.full_like(action, now.aux),
        record=lambda now: {"count": now.memory, "tokens": now.seen["pursuer"]},
    )(flight.keys(EPISODES), shift)

    shift = np.asarray(shift)
    np.testing.assert_allclose(out["x"][:, 0, :, 2], np.broadcast_to(5.0 + shift[:, None], (EPISODES, 4)))
    np.testing.assert_array_equal(out["count"], np.broadcast_to(np.arange(STEPS), (EPISODES, STEPS)))
    np.testing.assert_allclose(out["action"], np.broadcast_to(shift[:, None, None, None], (EPISODES, STEPS, 4, 4)))
    assert out["tokens"].shape == (EPISODES, STEPS, 3, 24)


def test_a_saved_flight_comes_back_with_its_header(run, base, tmp_path):
    fly = flight.flyer(run, cast={"evader": "cascade"}, changes={"collision_dist": 0.0}, trace=False)
    flight.save(tmp_path / "flight.npz", base, fly.header)
    out, header = flight.load(tmp_path / "flight.npz")

    assert set(out) == set(base) and all(np.array_equal(out[k], base[k], equal_nan=True) for k in base)
    assert header["run"] == str(run) and header["cast"] == {"evader": "cascade"}
    assert header["changes"] == {"collision_dist": "0.0"} and header["eval_seed"] == evaluate.EVAL_SEED


def test_a_change_of_what_an_attention_network_sees_is_refused(tmp_path):
    cfg, _, params, _, _ = team(net="attention", normalize_obs=False)
    (tmp_path / "run").mkdir()
    runner.write_config(tmp_path / "run", cfg, params)
    with pytest.raises(ValueError, match="does not read obs.actor"):
        flight.flyer(tmp_path / "run", see={"pursuer": lambda obs, now: obs})
