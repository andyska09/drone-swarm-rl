import math

import jax
import jax.numpy as jnp

ACTIVATIONS = {"tanh": jnp.tanh, "relu": jax.nn.relu}


def dense(layer, x):
    return x @ layer["kernel"] + layer["bias"]


def layer_norm(layer, x):
    centred = x - x.mean(-1, keepdims=True)
    return centred * jax.lax.rsqrt((centred**2).mean(-1, keepdims=True) + 1e-6) * layer["scale"] + layer["bias"]


def embed(actor, tokens, activation="tanh"):
    team = actor["params"]["TeamAttention_0"]
    x = ACTIVATIONS[activation](dense(team["Dense_0"], tokens))
    return layer_norm(team["LayerNorm_0"], x) if "LayerNorm_0" in team else x


def attention(actor, y):
    team = actor["params"]["TeamAttention_0"]
    scores = jnp.einsum("...id,...jd->...ij", dense(team["query"], y), dense(team["key"], y))
    return jax.nn.softmax(scores / math.sqrt(y.shape[-1]))


def head(actor, mixed, activation="tanh"):
    params = actor["params"]
    *hidden, last = sorted((k for k in params if k.startswith("Dense_")), key=lambda k: int(k[6:]))
    for name in hidden:
        mixed = ACTIVATIONS[activation](dense(params[name], mixed))
    return dense(params[last], mixed)


def forward(actor, tokens, activation="tanh", mix=None):
    y = embed(actor, tokens, activation)
    learned = attention(actor, y)
    alpha = learned if mix is None else mix(learned)
    message = jnp.einsum("...ij,...jd->...id", alpha, dense(actor["params"]["TeamAttention_0"]["value"], y))
    return head(actor, y + message, activation), learned


def only_self(alpha, now=None):
    del now
    return jnp.broadcast_to(jnp.eye(alpha.shape[-1]), alpha.shape)
