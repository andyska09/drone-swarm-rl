import collections
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from swarm import envs
from swarm.interp import network
from swarm.learn import evaluate, ppo, rundir, vecenv

CHUNK = 256

Now = collections.namedtuple("Now", "state obs t memory aux seen alpha action", defaults=(None, None, None))


def keys(n):
    return jax.random.split(jax.random.PRNGKey(evaluate.EVAL_SEED), n)


def weights(run, role, who):
    if isinstance(who, dict):
        return who
    file = Path(run) / (who or "latest.pkl")
    if who and not file.exists():
        file = Path(who)
    return rundir.load(file.parent, file.name)["params"][role]


def _hold(done, new, old):
    return jax.tree.map(lambda a, b: jnp.where(done, b, a), new, old)


def flyer(
    run,
    cast=None,
    changes=None,
    start=None,
    memory=None,
    remember=None,
    see=None,
    mix=None,
    act=None,
    record=None,
    trace=True,
):
    cfg = rundir.load_config(run)
    env, params = evaluate.eval_env(run)
    params = params.replace(**(changes or {}))
    slices = envs.role_slices(params.roles)
    cast, see = dict(cast or {}), see or {}
    if params.piloted:
        cast.setdefault(*params.piloted)
    pilots = {r: env.PILOTS[w](params, slices[r]) for r, w in cast.items() if isinstance(w, str) and w in env.PILOTS}
    net = ppo.make_net(cfg, env)[0]
    central = cfg.central_policy if cfg.central_policy in slices and cfg.central_policy not in pilots else None
    plain = [r for r in slices if r not in pilots and r != central]
    if net.attention and set(see) & set(plain):
        raise ValueError(f"the {cfg.net} network of {sorted(set(see) & set(plain))} does not read obs.actor")
    nets = {r: weights(run, r, cast.get(r)) for r in slices if r not in pilots}
    actor = ppo.make_actor(net, {r: slices[r] for r in plain})

    def decide(now, carry):
        obs = now.obs
        seen = {r: obs.actor[r] for r in plain}
        if central:
            seen[central] = ppo.team_tokens(obs, central, slices[central])
        seen = {r: see[r](x, now) if r in see else x for r, x in seen.items()}
        now = now._replace(seen=seen)
        mean, _ = actor(nets, obs.replace(actor={**obs.actor, **{r: seen[r] for r in plain}}))
        alpha = None
        if central:
            tokens = seen[central]
            mixed = (lambda a: mix(a, now)) if mix else None
            flown, alpha = network.forward(nets[central]["actor"], tokens, cfg.activation, mixed)
            if tokens.ndim == 3:
                own = jnp.arange(tokens.shape[0])
                flown, alpha = flown[own, own], alpha[own, own]
            mean = mean.at[slices[central]].set(flown)
        action = ppo.bound(mean)
        for role, (fly, _) in pilots.items():
            flown, carry[role] = fly(now.state, obs, carry[role])
            action = action.at[slices[role]].set(flown)
        now = now._replace(alpha=alpha, action=action)
        if act:
            now = now._replace(action=act(action, now))
        return now, carry

    def one(key, aux):
        _, state = env.reset(key, params)
        if start:
            state = start(state, aux)
        carry = {}
        for role, (_, begin) in pilots.items():
            state, carry[role] = begin(state)
        first = (state, env.get_obs(state, params), carry, memory(state, aux) if memory else None, jnp.bool_(False))

        def body(c, t):
            state, obs, carry, held, done = c
            now, carry = decide(Now(state, obs, t, held, aux), dict(carry))
            next_obs, next_state, _, ended, info = env.step(key, state, now.action, params)
            _, info = vecenv.at_limit(info, ended, t == params.max_steps - 1)
            kept = {}
            if trace:
                kept = {"drone": state.drone, "action": now.action, "alpha": now.alpha}
                kept |= record(now) if record else {}
            held = remember(held, now) if remember else held
            after = (_hold(done, next_state, state), _hold(done, next_obs, obs), carry, held, done | ended)
            return after, (kept, ~done, info["end"])

        (state, *_), (kept, live, ends) = jax.lax.scan(body, first, jnp.arange(params.max_steps))
        last = live.sum() - 1
        out = {k: v[last] for k, v in ends.items()} | {"ep_length": live.sum()}
        if trace:
            flown = kept.pop("drone")
            out |= {
                f: jnp.concatenate([getattr(flown, f), getattr(state.drone, f)[None]])
                for f in flown.__dataclass_fields__
            }
            out |= {k: v for k, v in kept.items() if v is not None} | {"live": live}
        return out

    fn = jax.jit(jax.vmap(one))

    def fly(keys, aux=None):
        aux = jnp.zeros(keys.shape[0]) if aux is None else aux
        parts = [
            jax.tree.map(np.asarray, fn(keys[i : i + CHUNK], jax.tree.map(lambda a: a[i : i + CHUNK], aux)))
            for i in range(0, keys.shape[0], CHUNK)
        ]
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    hooks = {"start": start, "memory": memory, "remember": remember, "mix": mix, "act": act, "record": record}
    fly.header = {
        "run": str(run),
        "cast": {r: w if isinstance(w, str) else "weights" for r, w in cast.items()},
        "changes": {k: str(v) for k, v in (changes or {}).items()},
        "hooks": sorted([k for k, v in hooks.items() if v] + [f"see_{r}" for r in see]),
        "eval_seed": evaluate.EVAL_SEED,
        "git": rundir.git_state(),
    }
    return fly


def save(file, out, header):
    np.savez_compressed(file, header=json.dumps(header), **out)


def load(file):
    with np.load(file) as z:
        return {k: z[k] for k in z.files if k != "header"}, json.loads(str(z["header"]))
