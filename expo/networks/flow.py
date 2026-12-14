from typing import Optional, Sequence

import flax.linen as nn
import jax.numpy as jnp

from expo.networks import MLP, default_init


class FlowActor(nn.Module):
    hidden_dims: Sequence[int]
    action_dim: int
    use_layer_norm: bool = False
    dropout_rate: Optional[float] = None
    use_pnorm: bool = False

    @nn.compact
    def __call__(
        self,
        observations: jnp.ndarray,
        noises: jnp.ndarray,
        training: bool = False,
    ) -> jnp.ndarray:
        inputs = jnp.concatenate([observations, noises], axis=-1)
        outputs = MLP(
            hidden_dims=self.hidden_dims,
            activate_final=True,
            use_layer_norm=self.use_layer_norm,
            dropout_rate=self.dropout_rate,
            use_pnorm=self.use_pnorm,
        )(inputs, training=training)
        outputs = nn.Dense(self.action_dim, kernel_init=default_init())(outputs)
        return nn.tanh(outputs)
