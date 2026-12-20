import bisect
import csv
import dataclasses
import functools
import hashlib
import json
import pickle
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from swarm import envs
from swarm.learn import pool, ppo, rundir, seats, vecenv

LEARNER_STATS = ("policy_loss", "value_loss", "entropy", "clipfrac", "approx_kl", "explained_var")


@dataclasses.dataclass
class State:
    update: int
    ts: dict
    env_params: object
    key: jax.Array
    learners: list


class OnePhase:
    sides = (None,)
    count = 1

    def rival_seat(self, env_params, side):
        del env_params, side

    def begin(self, path, generation, env_params, ts, key, learners):
        del path, generation, env_params
        return learners, ts, key

    def end(self, path, generation, ts, update):
        del path, generation, ts, update


class Piloted:
    sides = (None,)
    count = 1
    member = 0

    def __init__(self, cfg, env, piloted):
        self.cfg, self.env = cfg, env
        self.role, self.pilot = piloted

    def rival_seat(self, env_params, side):
        del side
        return seats.pool_seat(self.cfg, self.env, env_params, self.role, self.pilot)

    def begin(self, path, generation, env_params, ts, key, learners):
        del path, generation, learners
        weights = jax.tree.map(lambda x: x[None], ts[self.role].params["actor"])
        one_block = (jnp.full(1, self.member, jnp.int32), weights)
        key, k_reset, k_learn = jax.random.split(key, 3)
        start = functools.partial(self.rival_seat(env_params, None)[2], pool=one_block)
        obs, vec = vecenv.reset(k_reset, self.env, env_params, self.cfg, start)
        learning = {role: role != self.role for role in ts}
        return [ppo.Learner(vec, obs, k_learn, learning, one_block)], ts, key

    def end(self, path, generation, ts, update):
        del path, generation, ts, update


class Frozen(Piloted):
    member = 1

    def __init__(self, cfg, env):
        file = Path(cfg.frozen)
        ((role, self.params),) = rundir.load(file.parent, file.name)["params"].items()
        super().__init__(cfg, env, (role, pool.SEEDS[role]))

    def begin(self, path, generation, env_params, ts, key, learners):
        ts = {**ts, self.role: ts[self.role].replace(params=self.params)}
        return super().begin(path, generation, env_params, ts, key, learners)


def progress_columns(row, names):
    return [k for p in names for k in row if k == p or k.startswith(p + "_")]


def _jsonable(x):
    if isinstance(x, (np.ndarray, jax.Array)):
        return np.asarray(x).tolist()
    if dataclasses.is_dataclass(x):
        return {f.name: _jsonable(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, (tuple, list)):
        return [_jsonable(v) for v in x]
    return x


def spec_of(cfg, env_params):
    return {"train": _jsonable(cfg), "env": _jsonable(env_params)}


def write_config(path, cfg, env_params):
    spec = {**spec_of(cfg, env_params), "git": rundir.git_state()}
    (path / "config.json").write_text(json.dumps(spec, indent=2, sort_keys=True))


def new_run(cfg, env_params, root="runs"):
    digest = hashlib.sha256(json.dumps(spec_of(cfg, env_params), sort_keys=True).encode()).hexdigest()[:6]
    stamp = time.strftime("%Y%m%d-%H%M%S")

    path = Path(root) / f"{cfg.task}_{cfg.preset}_s{cfg.seed}_{stamp}_{digest}"
    (path / "checkpoints").mkdir(parents=True)
    write_config(path, cfg, env_params)
    return path


def learner_metrics(metrics, train, slices):
    frozen = {ppo.column(role, s, slices) for role, trains in train.items() if not trains for s in LEARNER_STATS}
    return {k: "" if k in frozen else float(v) for k, v in metrics.items()}


def _cut(file, keep):
    if not file.exists():
        return
    with file.open(newline="") as f:
        reader = csv.DictReader(f)
        rows = [row for row in reader if keep(row)]
        fields = reader.fieldnames
    with file.open("w", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def snapshot(path, update, ts):
    weights = {"update": update, "params": jax.device_get({r: t.params for r, t in ts.items()})}
    with (path / "checkpoints" / f"{update:07d}.pkl").open("wb") as f:
        pickle.dump(weights, f)
    return weights


def save(path, state):
    ts = state.ts
    weights = snapshot(path, state.update, ts)
    with (path / "latest.pkl").open("wb") as f:
        pickle.dump(
            {
                **weights,
                "opt_state": jax.device_get({r: t.opt_state for r, t in ts.items()}),
                "step": {r: int(t.step) for r, t in ts.items()},
                "key": jax.device_get(state.key),
                "learners": jax.device_get(state.learners),
                "env_params": state.env_params,
            },
            f,
        )


def start_wandb(cfg, path):
    import wandb

    return wandb.init(
        project="drone-swarm",
        name=path.name,
        config=dataclasses.asdict(cfg),
        dir=str(path),
    )


def _phases(cfg, env, env_params):
    if env_params.piloted:
        if cfg.generations:
            role, pilot = env_params.piloted
            raise ValueError(f"{cfg.preset} has no pools: {pilot} flies its {role}")
        return Piloted(cfg, env, env_params.piloted)
    if cfg.frozen:
        if cfg.generations:
            raise ValueError(f"a run with frozen={cfg.frozen} has no pools")
        return Frozen(cfg, env)
    return pool.Phases(cfg, env, env_params) if cfg.generations else OnePhase()


def _edges(cfg, phases):
    updates = cfg.num_updates // len(phases.sides)
    first = cfg.first_phase_steps // (cfg.num_envs * cfg.num_steps)
    if first and not cfg.generations:
        raise ValueError("first_phase_steps needs a run with pools")
    later = (updates - first) // (phases.count - 1) if first else updates // phases.count
    if later <= 0:
        raise ValueError(f"{cfg.num_updates} updates cannot fill {phases.count} phases")
    return [0] + [(first or later) + later * k for k in range(phases.count)]


def _updates(cfg, env, env_params, phases):
    return {side: ppo.make(cfg, env, env_params, phases.rival_seat(env_params, side))[1] for side in phases.sides}


def train(cfg, root="runs", use_wandb=False, env_params=None):
    env, preset = envs.make(cfg.task, cfg.preset)
    env_params = preset if env_params is None else env_params
    phases = _phases(cfg, env, env_params)
    path = new_run(cfg, env_params, root)
    ts, learner = ppo.make(cfg, env, env_params)[0](jax.random.PRNGKey(cfg.seed))
    state = State(0, ts, env_params, learner.key, [learner])
    return _run(cfg, env, path, state, phases, use_wandb)


def resume(path, use_wandb=False):
    path = Path(path)
    cfg = rundir.load_config(path)
    env, _ = rundir.load_env(path)
    saved = rundir.load(path)
    phases = _phases(cfg, env, saved["env_params"])
    ts = ppo.make(cfg, env, saved["env_params"])[0](jax.random.PRNGKey(cfg.seed))[0]
    ts = {
        role: t.replace(
            params=saved["params"][role],
            opt_state=saved["opt_state"][role],
            step=saved["step"][role],
        )
        for role, t in ts.items()
    }

    done = saved["update"]
    started = bisect.bisect_left(_edges(cfg, phases), done)
    _cut(path / "metrics.csv", lambda row: int(row["update"]) <= done)
    _cut(path / "hedge.csv", lambda row: int(row["generation"]) < started)
    rundir.say(path, f"resume at update {done}")

    state = State(done, ts, saved["env_params"], saved["key"], saved["learners"])
    return _run(cfg, env, path, state, phases, use_wandb)


def _run(cfg, env, path, state, phases, use_wandb):
    edges = _edges(cfg, phases)
    total = edges[-1]
    updates = _updates(cfg, env, state.env_params, phases)
    slices = envs.role_slices(state.env_params.roles)
    batch = len(phases.sides) * cfg.num_envs * cfg.num_steps

    tracker = start_wandb(cfg, path) if use_wandb else None
    rundir.say(
        path,
        f"{path}  {total} updates of {len(phases.sides)} x {cfg.num_envs} envs x {cfg.num_steps} "
        f"steps in {phases.count} phases",
    )
    first, clock = state.update, time.time()

    for u in range(first, total):
        generation = bisect.bisect_right(edges, u) - 1
        if u in edges:
            state.learners, state.ts, state.key = phases.begin(
                path, generation, state.env_params, state.ts, state.key, state.learners
            )

        for i, learner in enumerate(state.learners):
            side = learner.side
            (state.ts, state.learners[i]), metrics = updates[side](state.ts, learner)

            seconds = round(time.time() - clock, 1)
            row = {"update": u + 1, "steps": (u + 1) * batch, "seconds": seconds}
            if side is not None:
                row |= {"generation": generation, "training": side}
            row |= learner_metrics(metrics, learner.train, slices)
            rundir.append_row(path / "metrics.csv", row)
            if tracker is not None:
                logged = {f"{side}/{k}" if side else k: v for k, v in row.items() if v != ""}
                tracker.log(logged, step=row["steps"])
            if u == first or (u + 1) % cfg.log_every == 0:
                speed = (u + 1 - first) * batch / (time.time() - clock)
                rundir.say(
                    path,
                    f"{u + 1:6d} {row['steps']:>12,} {speed:>8.0f}/s  "
                    + (f"{side}  " if side else "")
                    + "  ".join(f"{k} {row[k]:8.3f}" for k in progress_columns(row, env.PROGRESS)),
                )

        if hasattr(env, "curriculum"):
            harder = env.curriculum(state.env_params, row)
            if harder is not None:
                state.env_params = harder
                updates = _updates(cfg, env, state.env_params, phases)
        state.update = u + 1
        if state.update in edges:
            phases.end(path, generation, state.ts, state.update)
        if state.update % cfg.checkpoint_every == 0 or state.update in edges:
            save(path, state)

    if tracker is not None:
        tracker.finish()
    return path, state
