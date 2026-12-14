import io
from pathlib import Path
from functools import partial

import gymnasium
import numpy as np
import ocbench
from etils import epath

from expo.data.dataset import Dataset
from expo.wrappers.gymnasium import GymnasiumAdapter


OCBENCH_ENV_KEYS = {
    spec.id for spec in ocbench.registry.values()
    if isinstance(spec.entry_point, str)
    and spec.entry_point.startswith("ocbench.envs.")
}
# MJWarp IDs use the same registrations with "-cpu" omitted.
OCBENCH_ENV_KEYS |= {name.replace("-cpu-", "-", 1) for name in OCBENCH_ENV_KEYS}


# Percentile action normalization adapted from OCBench.
# Source: https://github.com/seohongpark/ocbench/blob/ab6a2c2602b9ac2196e786aea7b7fab2fe779d98/impls/envs/env_utils.py#L11-L62
ACTION_PERCENTILES = (1, 99)
ACTION_CLIP = 5
GRIPPER_DIM = -1
GRIPPER_CLIP = 1


class ActionNormalizer:
    def __init__(self, q_low, q_high):
        self.q_low = np.asarray(q_low, dtype=np.float32).copy()
        self.q_high = np.asarray(q_high, dtype=np.float32).copy()
        self.q_low[GRIPPER_DIM], self.q_high[GRIPPER_DIM] = -GRIPPER_CLIP, GRIPPER_CLIP
        self.center = (self.q_low + self.q_high) / 2
        self.half_range = (self.q_high - self.q_low) / 2
        self.valid = self.half_range > 0
        self.action_high = np.full_like(self.q_high, ACTION_CLIP)
        self.action_high[GRIPPER_DIM] = GRIPPER_CLIP
        self.action_low = -self.action_high

    @classmethod
    def fit(cls, actions):
        return cls(*np.percentile(actions, ACTION_PERCENTILES, axis=0))

    def normalize(self, actions):
        normalized = np.zeros_like(actions, dtype=np.float32)
        normalized[..., self.valid] = (
            actions[..., self.valid] - self.center[self.valid]
        ) / self.half_range[self.valid]
        return np.clip(normalized, self.action_low, self.action_high)

    def unnormalize(self, actions):
        actions = np.clip(actions, self.action_low, self.action_high)
        return actions * self.half_range + self.center

    def save(self, path):
        path = epath.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = io.BytesIO()
        np.savez(payload, q_low=self.q_low, q_high=self.q_high)
        path.write_bytes(payload.getvalue())

    @classmethod
    def load(cls, path):
        with np.load(io.BytesIO(epath.Path(path).read_bytes())) as data:
            return cls(data["q_low"], data["q_high"])


class ActionNormWrapper(gymnasium.ActionWrapper):
    def __init__(self, env, action_normalizer):
        super().__init__(env)
        self.action_normalizer = action_normalizer
        self.action_space = gymnasium.spaces.Box(
            low=action_normalizer.action_low, high=action_normalizer.action_high,
            dtype=np.float32,
        )

    def action(self, action):
        action = self.action_normalizer.unnormalize(action)
        return np.clip(action, self.env.action_space.low, self.env.action_space.high)


def get_ocbench_env(env_name, action_normalizer=None):
    env = ocbench.make(env_name)
    if action_normalizer is not None:
        env = ActionNormWrapper(env, action_normalizer)
    return GymnasiumAdapter(env)


def process_ocbench_dataset(data, num_data=0):
    """Convert dense, episode-packed state data without changing action coordinates."""
    if int(data["observation_interval"]) != 1 or data["observations"].ndim != 2:
        raise ValueError("OCBench CPU training requires dense state observations.")
    offsets, _ = ocbench.get_episode_offsets(data)
    episodes = min(num_data, len(offsets) - 1) if num_data else len(offsets) - 1
    size = offsets[episodes]
    # Each completed episode contributes one extra final observation.
    indices = np.arange(size) + np.repeat(np.arange(episodes), np.diff(offsets[:episodes + 1]))
    return dict(
        observations=data["observations"][indices].astype(np.float32),
        next_observations=data["observations"][indices + 1].astype(np.float32),
        actions=data["actions"][:size].astype(np.float32),
        rewards=data["rewards"][:size].astype(np.float32),
        masks=data["masks"][:size].astype(np.float32),
        dones=data["terminals"][:size].astype(np.float32),
    )


def make_ocbench_env_and_dataset(
    env_name, dataset_path, num_data=0, seed=0, success_only=False,
    action_normalization=True, ckpt_dir="",
):
    # OCBench's Bowling baseline keeps all episodes, including partial scores.
    if env_name.startswith("bowling-"):
        success_only = False
    normalizer_path = epath.Path(ckpt_dir) / "action_normalizer.npz" if ckpt_dir else None
    if normalizer_path:
        if normalizer_path.exists() and not action_normalization:
            raise ValueError("This checkpoint uses action_normalization=True.")
        if action_normalization and not normalizer_path.exists() and any(
            p.name.isdigit() for p in normalizer_path.parent.glob("*")
        ):
            raise ValueError("Cannot enable action normalization on an unnormalized checkpoint.")
    if dataset_path:
        path = Path(dataset_path).expanduser()
        paths = sorted(p for p in path.glob("*.npz") if not p.name.endswith("-val.npz")) if path.is_dir() else [path]
    else:
        paths, _ = ocbench.download_datasets(env_name)
    normalizer = None
    if action_normalization:
        if normalizer_path and epath.Path(normalizer_path).exists():
            normalizer = ActionNormalizer.load(normalizer_path)
        else:
            # Fit on all training shards, before success filtering or num_data.
            sizes = []
            for path in paths:
                with np.load(path) as shard:
                    sizes.append(len(shard["terminals"]))
            offset = 0
            for path, size in zip(paths, sizes):
                with np.load(path) as shard:
                    values = shard["actions"]
                if offset == 0:
                    actions = np.empty((sum(sizes), *values.shape[1:]), dtype=np.float32)
                actions[offset:offset + size] = values
                offset += size
            normalizer = ActionNormalizer.fit(actions)
            del actions, values
            if normalizer_path:
                normalizer.save(normalizer_path)

    episode_mask = None
    if success_only:
        episode_mask = []
        for path in paths:
            with np.load(path) as shard:
                offsets = np.concatenate([[0], np.flatnonzero(shard["terminals"]) + 1])
                rewards = shard["rewards"]
            episode_mask.extend(
                np.any(rewards[start:end] == 1)
                for start, end in zip(offsets[:-1], offsets[1:])
            )
        if not any(episode_mask):
            raise ValueError("No successful episodes found in the OCBench dataset.")
    data = ocbench.load_dataset(paths, episode_mask=episode_mask)
    dataset = process_ocbench_dataset(data, num_data)
    if normalizer is not None:
        dataset["actions"] = normalizer.normalize(dataset["actions"])
    return Dataset(dataset, seed=seed), partial(get_ocbench_env, env_name, action_normalizer=normalizer)
