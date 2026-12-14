import numpy as np
from flax.core import frozen_dict

from expo.data.dataset import Dataset


def chunk_transitions(data, indices, lengths, discount):
    """Build a batch from window indices (B, H) and actual lengths (B,)."""
    batch_size, chunk_size = indices.shape
    offsets = np.arange(chunk_size)
    valid = offsets < lengths[:, None]
    # Repeat the last executed action to fill short windows.
    indices = np.take_along_axis(indices, np.minimum(offsets, lengths[:, None] - 1), axis=1)
    first, last = indices[:, 0], indices[:, -1]
    return dict(
        observations=data["observations"][first],
        actions=data["actions"][indices].reshape(batch_size, chunk_size * data["actions"].shape[-1]),
        valid=valid,
        rewards=np.sum(data["rewards"][indices] * valid * discount ** offsets, axis=1).astype(np.float32),
        discounts=np.asarray(discount ** lengths, dtype=np.float32),
        masks=data["masks"][last],
        dones=data["dones"][last],
        next_observations=data["next_observations"][last],
    )


class ChunkedDataset(Dataset):
    """Keep primitive transitions; construct only the sampled action chunks."""

    def __init__(self, dataset_dict, chunk_size, discount, seed=None):
        super().__init__({k: np.asarray(v, dtype=np.float32) for k, v in dataset_dict.items()}, seed=seed)
        self.episode_ends = np.flatnonzero(self.dataset_dict["dones"] > 0.5)
        if len(self.episode_ends) == 0 or self.episode_ends[-1] != len(self) - 1:
            self.episode_ends = np.append(self.episode_ends, len(self) - 1)
        self.chunk_size = chunk_size
        self.discount = discount

    def sample(self, batch_size, indx=None):
        if indx is None:
            indx = self.np_random.integers(len(self), size=batch_size)
        indx = np.asarray(indx)
        ends = self.episode_ends[np.searchsorted(self.episode_ends, indx)]
        lengths = np.minimum(self.chunk_size, ends - indx + 1)
        indices = np.minimum(indx[:, None] + np.arange(self.chunk_size), ends[:, None])
        return frozen_dict.freeze(chunk_transitions(
            self.dataset_dict, indices, lengths, self.discount,
        ))


def make_chunked_dataset(dataset_dict, chunk_size, discount):
    """Convert a per-timestep transition dataset into action-chunked transitions.

    For every timestep t we emit one transition
        (s_t, [a_t, ..., a_{t+H-1}], R, s_{t+h})
    where H = chunk_size, h = min(H, steps remaining in the trajectory) and
        R = sum_{k=0}^{h-1} discount^k * r_{t+k}.

    Each transition stores discount ** h. Actions are right-padded by
    repeating the last action so every chunk has dimension H * action_dim.

    `dones` here mark trajectory boundaries (as produced by RoboD4RLDataset).
    """
    obs = np.asarray(dataset_dict['observations'], dtype=np.float32)
    act = np.asarray(dataset_dict['actions'], dtype=np.float32)
    rew = np.asarray(dataset_dict['rewards'], dtype=np.float32)
    mask = np.asarray(dataset_dict['masks'], dtype=np.float32)
    done = np.asarray(dataset_dict['dones'], dtype=np.float32)
    next_obs = np.asarray(dataset_dict['next_observations'], dtype=np.float32)

    n = len(obs)
    obs_dim = obs.shape[-1]
    adim = act.shape[-1]

    # Inclusive trajectory-end indices.
    ends = np.where(done > 0.5)[0]
    if len(ends) == 0 or ends[-1] != n - 1:
        ends = np.append(ends, n - 1)

    c_obs = np.empty((n, obs_dim), dtype=np.float32)
    c_act = np.empty((n, chunk_size * adim), dtype=np.float32)
    c_rew = np.empty((n,), dtype=np.float32)
    c_discount = np.empty((n,), dtype=np.float32)
    c_mask = np.empty((n,), dtype=np.float32)
    c_done = np.empty((n,), dtype=np.float32)
    c_next = np.empty((n, obs_dim), dtype=np.float32)

    data = dict(observations=obs, actions=act, rewards=rew, masks=mask,
                dones=done, next_observations=next_obs)
    idx = 0
    start = 0
    for end in ends:
        for t in range(start, end + 1):
            h = min(chunk_size, end + 1 - t)
            batch = chunk_transitions(
                data, np.minimum(np.arange(t, t + chunk_size), end)[None],
                np.array([h]), discount,
            )
            c_obs[idx] = batch["observations"][0]
            c_act[idx] = batch["actions"][0]
            c_rew[idx] = batch["rewards"][0]
            c_discount[idx] = batch["discounts"][0]
            c_next[idx] = batch["next_observations"][0]
            c_mask[idx] = batch["masks"][0]
            c_done[idx] = batch["dones"][0]
            idx += 1
        start = end + 1

    chunked = {
        'observations': c_obs,
        'actions': c_act,
        'rewards': c_rew,
        'discounts': c_discount,
        'masks': c_mask,
        'dones': c_done,
        'next_observations': c_next,
    }
    print(f"Built chunked dataset: chunk_size={chunk_size}, "
          f"transitions={n}, action_dim={chunk_size * adim}")
    return Dataset(chunked)
