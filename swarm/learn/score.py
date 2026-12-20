import dataclasses
import pickle
import shutil
import time
from pathlib import Path

import jax
import jax.numpy as jnp

from swarm import envs
from swarm.learn import ppo, rundir, runner

TEAM, EVADER = "pursuer", "evader"
SEEDS = (0, 1, 2, 3, 4)
STEPS = 500_000_000


def team_file(run, cfg):
    file = Path(run) / "pool" / f"{TEAM}_{cfg.generations:02d}.pkl"
    if not cfg.generations or not file.exists():
        raise ValueError(f"{run} is not a finished pool run: it has no {file.name}")
    return file


def train(run, seeds=SEEDS, steps=STEPS):
    pooled = rundir.load_config(run)
    env, env_params = rundir.load_env(run)
    cfg = dataclasses.replace(
        pooled,
        total_timesteps=steps,
        generations=0,
        first_phase_steps=0,
        frozen=str(team_file(run, pooled)),
    )

    folder = Path(run) / "score"
    shutil.rmtree(folder, ignore_errors=True)
    folders = [folder / f"{EVADER}_s{seed}" for seed in seeds]
    for seed, path in zip(seeds, folders):
        path.mkdir(parents=True)
        runner.write_config(path, dataclasses.replace(cfg, seed=seed), env_params)

    phases = runner.Frozen(cfg, env)
    init, update = ppo.make(cfg, env, env_params, phases.rival_seat(env_params, None))

    def first(key):
        ts, learner = init(key)
        (learner,), ts, _ = phases.begin(None, 0, env_params, ts, learner.key, [learner])
        return ts, learner

    ts, learner = jax.vmap(first)(jnp.stack([jax.random.PRNGKey(seed) for seed in seeds]))
    update_all = jax.jit(jax.vmap(update))

    slices = envs.role_slices(env_params.roles)
    learns = {role: role != phases.role for role in slices}
    batch = cfg.num_envs * cfg.num_steps
    rundir.say(
        folder,
        f"{folder}  {len(seeds)} evaders at once, {cfg.num_updates} updates of {cfg.num_envs} envs x "
        f"{cfg.num_steps} steps each",
    )
    clock = time.time()

    for u in range(cfg.num_updates):
        (ts, learner), metrics = update_all(ts, learner)
        metrics = jax.device_get(metrics)
        seconds = round(time.time() - clock, 1)
        for i, path in enumerate(folders):
            row = {"update": u + 1, "steps": (u + 1) * batch, "seconds": seconds}
            row |= runner.learner_metrics({k: v[i] for k, v in metrics.items()}, learns, slices)
            rundir.append_row(path / "metrics.csv", row)
        if u == 0 or (u + 1) % cfg.log_every == 0:
            speed = (u + 1) * batch * len(seeds) / (time.time() - clock)
            rundir.say(folder, f"{u + 1:6d} {(u + 1) * batch:>12,} {speed:>8.0f}/s")

    params = jax.device_get(ts[EVADER].params)
    for i, path in enumerate(folders):
        weights = {"update": cfg.num_updates, "params": {EVADER: jax.tree.map(lambda x: x[i], params)}}
        with (path / f"{EVADER}.pkl").open("wb") as f:
            pickle.dump(weights, f)
    return folders
