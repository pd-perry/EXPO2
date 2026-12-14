from enum import Enum
from functools import partial
from math import isfinite
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct
from flax.training.train_state import TrainState

from expo.agents.sac.expo_learner import EXPOBaseLearner, compute_q
from expo.networks import subsample_ensemble
from expo.networks.flow import FlowActor


class SelectionMode(Enum):
    ALL = "all"
    FIRST_ENSEMBLE = "first_ensemble"
    OWN_REUSE = "own_reuse"
    OWN_RESAMPLE = "own_resample"
    OWN_SCORE = "own_score"


class EXPO2Learner(EXPOBaseLearner):
    E: int = struct.field(pytree_node=False, default=1)
    num_edit_policies: int = struct.field(pytree_node=False, default=1)
    edit_action_scales: tuple = struct.field(pytree_node=False, default=(1.0,))
    selection_mode: SelectionMode = struct.field(pytree_node=False, default=SelectionMode.ALL)
    rollout_num_min_qs: Optional[int] = struct.field(pytree_node=False, default=None)

    @classmethod
    def create(
        cls, seed, observation_space, action_space,
        selection_mode=SelectionMode.ALL, num_qs=2, num_min_qs=None,
        edit_action_scales=(0.05, 0.2, 0.7), rollout_num_min_qs=None,
        num_edit_policies=3, hidden_dims=(256, 256), actor_drop=None,
        use_pnorm=False, N=32, E=1, **kwargs,
    ):
        assert type(num_qs) is int and num_qs > 0, num_qs
        assert num_min_qs is None or (type(num_min_qs) is int and 0 < num_min_qs <= num_qs), (num_min_qs, num_qs)
        assert rollout_num_min_qs is None or (
            type(rollout_num_min_qs) is int and 0 < rollout_num_min_qs <= num_qs
        ), (rollout_num_min_qs, num_qs)
        assert type(edit_action_scales) is tuple, edit_action_scales
        selection_mode = SelectionMode(selection_mode)
        assert type(num_edit_policies) is int and num_edit_policies > 0, num_edit_policies
        assert len(edit_action_scales) == num_edit_policies, (num_edit_policies, edit_action_scales)
        assert all(isfinite(scale) and scale >= 0 for scale in edit_action_scales), edit_action_scales
        assert type(N) is int and N > 0, N
        assert "edit_action_scale" not in kwargs, "Use edit_action_scales"
        assert type(E) is int and E > 0, E
        agent = super().create(
            seed, observation_space, action_space, hidden_dims=hidden_dims,
            actor_drop=actor_drop, use_pnorm=use_pnorm, N=N,
            num_qs=num_qs, num_min_qs=num_min_qs, **kwargs,
        )
        actor_def = FlowActor(
            hidden_dims=hidden_dims, action_dim=agent.action_dim,
            dropout_rate=actor_drop, use_pnorm=use_pnorm,
        )
        observations = jnp.zeros((1, observation_space.shape[-1] + agent.action_dim))
        noises = jnp.zeros((1, agent.action_dim))
        rng, key = jax.random.split(agent.rng)

        def create_actor(key):
            params = actor_def.init(key, observations, noises)["params"]
            return TrainState.create(
                apply_fn=actor_def.apply, params=params, tx=agent.edit_actor.tx,
            )

        edit_actor = jax.vmap(create_actor)(jax.random.split(key, num_edit_policies))
        rng, key = jax.random.split(rng)
        critic_def = agent.critic.apply_fn.__self__
        observations = jnp.zeros((1, observation_space.shape[-1]))
        actions = jnp.zeros((1, agent.action_dim))

        def create_critic(key):
            params = critic_def.init(key, observations, actions)["params"]
            return TrainState.create(apply_fn=agent.critic.apply_fn, params=params, tx=agent.critic.tx)

        critic = jax.vmap(create_critic)(jax.random.split(key, num_edit_policies))
        target_critic = jax.vmap(lambda params: TrainState.create(
            apply_fn=agent.target_critic.apply_fn, params=params, tx=agent.target_critic.tx,
        ))(critic.params)
        return agent.replace(
            edit_actor=edit_actor, critic=critic, target_critic=target_critic, rng=rng,
            E=E, num_edit_policies=num_edit_policies, edit_action_scales=edit_action_scales,
            selection_mode=selection_mode, rollout_num_min_qs=rollout_num_min_qs,
        )

    @staticmethod
    def create_edit_state(
        actor_key, temp_key, observations, action_dim, hidden_dims, actor_drop,
        use_pnorm, actor_lr, temp_lr, init_temperature, target_entropy,
        adjust_target_entropy, edit_action_scale, entropy_scale, backup_entropy,
    ):
        del temp_key, temp_lr, init_temperature, target_entropy
        del adjust_target_entropy, edit_action_scale, entropy_scale, backup_entropy
        edit_actor_def = FlowActor(
            hidden_dims=hidden_dims,
            action_dim=action_dim,
            dropout_rate=actor_drop,
            use_pnorm=use_pnorm,
        )
        noises = jnp.zeros(observations.shape[:-1] + (action_dim,))
        edit_observations = jnp.concatenate([observations, jnp.ones_like(noises)], axis=-1)
        edit_actor_params = edit_actor_def.init(actor_key, edit_observations, noises)["params"]
        edit_actor = TrainState.create(
            apply_fn=edit_actor_def.apply,
            params=edit_actor_params,
            tx=optax.adam(learning_rate=actor_lr),
        )
        return dict(edit_actor=edit_actor)

    def _sample_policy_edits(self, rng, observations):
        key, rng = jax.random.split(rng)
        noises = jax.random.normal(key, observations.shape[:-1] + (self.action_dim,))
        actions = self.edit_actor.apply_fn(
            {"params": self.edit_actor.params}, observations, noises, training=False
        )
        return actions, rng

    def _update_policy_editor(self, batch, scale):
        noise_key, critic_key, dropout_key, rng = jax.random.split(self.rng, 4)
        noises = jax.random.normal(noise_key, batch["actions"].shape)
        edit_observations = jnp.concatenate([batch["observations"], batch["actions"]], axis=-1)

        def edit_actor_loss_fn(actor_params):
            residuals = self.edit_actor.apply_fn(
                {"params": actor_params},
                edit_observations,
                noises,
                training=True,
                rngs={"dropout": dropout_key},
            )
            actions = batch["actions"] + scale * residuals
            qs = self.critic.apply_fn(
                {"params": self.critic.params},
                batch["observations"],
                actions,
                True,
                rngs={"dropout": critic_key},
            )
            q_value = qs.mean()
            return -q_value, {"edit_q": q_value, "edit_actor_loss": -q_value}

        grads, info = jax.grad(edit_actor_loss_fn, has_aux=True)(self.edit_actor.params)
        edit_actor = self.edit_actor.apply_gradients(grads=grads)
        return self.replace(edit_actor=edit_actor, rng=rng), info

    def _policy_candidates(self, rng, observations, actions, scale):
        assert observations.ndim == 2 and actions.ndim == 3, (observations.shape, actions.shape)
        assert actions.shape == (observations.shape[0], self.N, self.action_dim), actions.shape
        base_actions = jnp.repeat(actions, self.E, axis=1)
        edit_observations = jnp.concatenate([
            jnp.repeat(observations[:, None], base_actions.shape[1], axis=1), base_actions,
        ], axis=-1)
        residuals, rng = self._sample_policy_edits(rng, edit_observations)
        edited = base_actions + scale * residuals
        return jnp.concatenate([actions, edited], axis=1), rng

    @jax.jit
    def _select_policy_actions(self, observations, scale):
        """Select a TD backup action using this editor and its own critic ensemble."""
        assert observations.ndim == 2, observations.shape
        repeated = jnp.repeat(observations, self.N, axis=0)
        actions, rng = self.sample_base_actions(repeated, training=True)
        actions = actions.reshape(observations.shape[0], self.N, self.action_dim)
        actions, rng = self._policy_candidates(rng, observations, actions, scale)
        if actions.shape[1] == 1:
            return actions[:, 0], rng
        rng, key = jax.random.split(rng)
        target_params = subsample_ensemble(
            key, self.target_critic.params, self.num_min_qs, self.num_qs,
        )
        qs = compute_q(
            self.target_critic.apply_fn, target_params,
            jnp.repeat(observations, actions.shape[1], axis=0),
            actions.reshape(-1, self.action_dim),
        )
        qs = qs.reshape(observations.shape[0], actions.shape[1])
        return actions[jnp.arange(observations.shape[0]), jnp.argmax(qs, axis=1)], rng

    def update_policies(self, batch, update_critic):
        rng, key = jax.random.split(self.rng)

        def update(actor, critic, target_critic, scale, key):
            agent = self.replace(edit_actor=actor, critic=critic, target_critic=target_critic, rng=key)
            if update_critic:
                next_actions, _ = agent._select_policy_actions(batch["next_observations"], scale)
                agent, info = agent._update_critic(batch, next_actions)
            else:
                agent, info = agent._update_policy_editor(batch, scale)
            return agent.edit_actor, agent.critic, agent.target_critic, info

        actor, critic, target_critic, policy_info = jax.vmap(update)(
            self.edit_actor, self.critic, self.target_critic,
            jnp.asarray(self.edit_action_scales),
            jax.random.split(key, self.num_edit_policies),
        )
        info = {name: values.mean() for name, values in policy_info.items()}
        for i in range(self.num_edit_policies):
            info.update({f"{name}_{i}": values[i] for name, values in policy_info.items()})
        return self.replace(edit_actor=actor, critic=critic, target_critic=target_critic, rng=rng), info

    def update_critic(self, batch):
        return self.update_policies(batch, update_critic=True)

    def update_edit_actor(self, batch):
        return self.update_policies(batch, update_critic=False)

    def pooled_params(self, params):
        return jax.tree_util.tree_map(lambda x: x.reshape((x.shape[0] * x.shape[1],) + x.shape[2:]), params)

    def sample_pooled_params(self, rng):
        rng, key = jax.random.split(rng)
        params = subsample_ensemble(
            key, self.pooled_params(self.target_critic.params),
            self.num_min_qs, self.num_edit_policies * self.num_qs,
        )
        count = self.num_edit_policies * self.num_qs if self.num_min_qs is None else self.num_min_qs
        return params, count, rng

    def candidate_scores(self, params, count, observations, actions):
        critic_fn = self.target_critic.apply_fn.__self__.clone(num=count).apply
        qs = compute_q(
            critic_fn, params, jnp.repeat(observations, actions.shape[1], axis=0),
            actions.reshape(-1, self.action_dim),
        )
        return qs.reshape(observations.shape[0], actions.shape[1])

    def best_candidates(self, actions, scores):
        return actions[jnp.arange(actions.shape[0]), jnp.argmax(scores, axis=1)]

    def action_candidates(self, rng, observations, actions):
        def sample_edits(actor, scale, key):
            policy = self.replace(edit_actor=actor)
            candidates, _ = policy._policy_candidates(key, observations, actions, scale)
            return candidates[:, self.N:]

        rng, key = jax.random.split(rng)
        edits = jax.vmap(sample_edits, out_axes=1)(
            self.edit_actor, jnp.asarray(self.edit_action_scales),
            jax.random.split(key, self.num_edit_policies),
        )
        edits = edits.reshape(observations.shape[0], -1, self.action_dim)
        return jnp.concatenate([actions, edits], axis=1), rng

    def select_candidates(self, rng, observations, actions):
        edits_per_policy = self.N * self.E
        assert actions.shape == (
            observations.shape[0], self.N + self.num_edit_policies * edits_per_policy, self.action_dim,
        ), actions.shape
        if self.selection_mode is SelectionMode.ALL:
            params, count, rng = self.sample_pooled_params(rng)
        elif self.selection_mode is SelectionMode.FIRST_ENSEMBLE:
            rng, key = jax.random.split(rng)
            params = subsample_ensemble(
                key, jax.tree_util.tree_map(lambda x: x[0], self.target_critic.params),
                self.num_min_qs, self.num_qs,
            )
            count = self.num_qs if self.num_min_qs is None else self.num_min_qs
        elif self.selection_mode in (SelectionMode.OWN_REUSE, SelectionMode.OWN_RESAMPLE, SelectionMode.OWN_SCORE):
            rng, key = jax.random.split(rng)
            params = jax.vmap(lambda key, params: subsample_ensemble(
                key, params, self.num_min_qs, self.num_qs,
            ))(jax.random.split(key, self.num_edit_policies), self.target_critic.params)
            count = self.num_qs if self.num_min_qs is None else self.num_min_qs
            edits = actions[:, self.N:].reshape(
                observations.shape[0], self.num_edit_policies, edits_per_policy, self.action_dim,
            ).swapaxes(0, 1)
            bases = jnp.broadcast_to(actions[None, :, :self.N], (
                self.num_edit_policies, observations.shape[0], self.N, self.action_dim,
            ))
            candidates = jnp.concatenate([bases, edits], axis=2)
            scores = jax.vmap(lambda params, candidates: self.candidate_scores(
                params, count, observations, candidates,
            ))(params, candidates)
            finalists = jax.vmap(self.best_candidates)(candidates, scores)
            actions = finalists.swapaxes(0, 1)
            if self.selection_mode is SelectionMode.OWN_SCORE:
                return self.best_candidates(actions, scores.max(axis=2).swapaxes(0, 1)), rng
            if self.selection_mode is SelectionMode.OWN_REUSE:
                params = self.pooled_params(params)
                count *= self.num_edit_policies
            elif self.selection_mode is SelectionMode.OWN_RESAMPLE:
                params, count, rng = self.sample_pooled_params(rng)
            else:
                raise ValueError(f"Unknown selection mode: {self.selection_mode}")
        else:
            raise ValueError(f"Unknown selection mode: {self.selection_mode}")
        scores = self.candidate_scores(params, count, observations, actions)
        return self.best_candidates(actions, scores), rng

    @partial(jax.jit, static_argnames="training")
    def _select_actions(self, observations, training):
        assert observations.ndim == 2, observations.shape
        actions, rng = self.sample_base_actions(jnp.repeat(observations, self.N, axis=0), training=training)
        actions = actions.reshape(observations.shape[0], self.N, self.action_dim)
        actions, rng = self.action_candidates(rng, observations, actions)
        selector = self
        if not training and self.rollout_num_min_qs is not None:
            selector = self.replace(num_min_qs=self.rollout_num_min_qs)
        return selector.select_candidates(rng, observations, actions)

    def sample_batch_actions(self, observations):
        actions, _ = self._select_actions(jnp.asarray(observations), training=True)
        return actions

    def sample_actions(self, observations):
        observations = jnp.asarray(observations)
        assert observations.ndim == 1, observations.shape
        actions, rng = self._select_actions(observations[None], training=False)
        return np.asarray(actions[0]), self.replace(rng=rng)

    def eval_actions(self, observations):
        return self.sample_actions(observations)
