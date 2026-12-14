"""State-based BC networks and flow helpers from OCBench (Copyright (c) 2024 OCBench Authors; MIT, see LICENSE).

Source: seohongpark/ocbench@ab6a2c2602b9ac2196e786aea7b7fab2fe779d98
"""

from functools import partial
from typing import Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp


class ResidualMLP(nn.Module):
    hidden_dims: Sequence[int]
    output_dim: int
    layer_norm: bool = True

    @nn.compact
    def __call__(self, x):
        width = self.hidden_dims[0]
        assert len(self.hidden_dims) % 2 == 0
        assert all(dim == width for dim in self.hidden_dims)
        init = nn.initializers.variance_scaling(1.0, 'fan_avg', 'uniform')
        x = nn.Dense(width, kernel_init=init)(x)
        x = nn.gelu(x)
        if self.layer_norm:
            x = nn.LayerNorm()(x)
        for _ in range(len(self.hidden_dims) // 2):
            residual = x
            x = nn.Dense(width, kernel_init=init)(x)
            x = nn.gelu(x)
            if self.layer_norm:
                x = nn.LayerNorm()(x)
            x = nn.Dense(width, kernel_init=init)(x)
            x = residual + x
            x = nn.gelu(x)
            if self.layer_norm:
                x = nn.LayerNorm()(x)
        return nn.Dense(self.output_dim, kernel_init=init)(x)


class DeterministicActor(nn.Module):
    hidden_dims: Sequence[int]
    action_dim: int
    layer_norm: bool = True

    @nn.compact
    def __call__(self, observations):
        return ResidualMLP(self.hidden_dims, self.action_dim, self.layer_norm)(observations)


DEFAULT_HIDDEN_DIMS = (1024,) * 8


class ActorVectorField(nn.Module):
    action_dim: int
    hidden_dims: Sequence[int] = DEFAULT_HIDDEN_DIMS
    layer_norm: bool = True

    def setup(self):
        self.mlp = ResidualMLP(self.hidden_dims, self.action_dim, self.layer_norm)

    def __call__(self, observations, actions, times):
        freqs = jnp.arange(1, 33, dtype=times.dtype)
        angles = 2 * jnp.pi * times * freqs
        time_features = jnp.concatenate([times, jnp.cos(angles), jnp.sin(angles)], axis=-1)
        return self.mlp(jnp.concatenate([observations, actions, time_features], axis=-1))


DEFAULT_FLOW_STEPS = 10
DEFAULT_BETAS = (1.0, 1.5)


def flow_matching_loss(apply_fn, params, observations, actions, rng, betas=DEFAULT_BETAS, mask=None):
    x_rng, t_rng = jax.random.split(rng)
    x_0 = jax.random.normal(x_rng, actions.shape)
    shape = (actions.shape[0], 1)
    a, b = betas
    if a == 1.0:
        t = 1 - (1 - jax.random.uniform(t_rng, shape)) ** (1 / b)
    else:
        t = jax.random.beta(t_rng, a, b, shape)
    x_t = (1 - t) * x_0 + t * actions
    pred = apply_fn({'params': params}, observations, x_t, t)
    loss = (pred.astype(jnp.float32) - (actions - x_0)) ** 2
    if mask is not None:
        loss = loss * mask
    return jnp.mean(loss)


@partial(jax.jit, static_argnames=('apply_fn', 'flow_steps'))
def compute_flow_actions(apply_fn, params, observations, noises, flow_steps=DEFAULT_FLOW_STEPS):
    actions = noises
    for i in range(flow_steps):
        t = jnp.full((*observations.shape[:-1], 1), i / flow_steps)
        velocity = apply_fn({'params': params}, observations, actions, t)
        actions = actions + velocity.astype(jnp.float32) / flow_steps
    return actions


def sample_flow_actions(apply_fn, params, observations, rng, action_dim, flow_steps=DEFAULT_FLOW_STEPS):
    rng, key = jax.random.split(rng)
    noises = jax.random.normal(key, (*observations.shape[:-1], action_dim))
    actions = compute_flow_actions(apply_fn, params, observations, noises, flow_steps)
    return actions, rng
