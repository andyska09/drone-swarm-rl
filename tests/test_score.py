import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import numpy as np

from swarm import envs
from swarm.learn import config, pool, ppo, rundir, runner, score


def pool_run(path):
    cfg = config.TrainConfig(
        task="chase",
        preset="default",
        num_envs=8,
        num_steps=8,
        num_minibatches=2,
        generations=1,
        log_every=100,
    )
    env, env_params = envs.make(cfg.task, cfg.preset)
    ts, _ = ppo.make(cfg, env, env_params)[0](jax.random.PRNGKey(7))
    path.mkdir()
    runner.write_config(path, cfg, env_params)
    pool.save_member(path, "pursuer", cfg.generations, ts["pursuer"].params, 0)
    return cfg


def test_evaders_trained_at_once_match_evaders_trained_alone(tmp_path):
    run = tmp_path / "run"
    cfg = pool_run(run)
    steps = cfg.num_envs * cfg.num_steps * 3
    seeds = (0, 1)

    folders = score.train(run, seeds, steps)

    for seed, folder in zip(seeds, folders):
        alone = dataclasses.replace(
            cfg,
            seed=seed,
            total_timesteps=steps,
            generations=0,
            frozen=str(score.team_file(run, cfg)),
        )
        _, state = runner.train(alone, root=tmp_path / "alone")
        at_once = rundir.load(folder, "evader.pkl")["params"]["evader"]
        for a, b in zip(jax.tree.leaves(at_once), jax.tree.leaves(state.ts["evader"].params), strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-9)
