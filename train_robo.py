"""Train on Robomimic environments with state observations."""
import functools
import os

# Set before importing the shared trainer, which imports wandb.
os.environ.setdefault("WANDB__SERVICE_WAIT", "300")

import cloudpickle as pickle
import numpy as np
from absl import app, flags

from expo import persist, training, training_flags

FLAGS = training_flags.FLAGS
flags.adopt_module_key_flags(training_flags)

from robomimic.utils.dataset import SequenceDataset
from expo.data.robomimic_datasets import (
    process_robomimic_dataset, get_robomimic_env, RoboD4RLDataset,
    ENV_TO_HORIZON_MAP as ROBOMIMIC_ENV_TO_HORIZON_MAP, OBS_KEYS,
)


def prepare_environment(args):
    """Select data and environment using environment flags only."""
    if args.env_name not in ROBOMIMIC_ENV_TO_HORIZON_MAP:
        raise ValueError(f"Unsupported environment: {args.env_name!r}. "
                         "Expected a Robomimic task; use train_ocbench.py for OCBench.")
    if not args.dataset_path:
        raise ValueError("Robomimic requires --dataset_path pointing to its HDF5 dataset.")
    dataset_path = persist.stage_local(args.dataset_path)

    if args.dataset_dir != '' and args.dataset_dir != 'mh'and args.dataset_dir != 'ph':
        with open(args.dataset_dir, 'rb') as handle:
            dataset = pickle.load(handle)

        dataset['rewards'] = dataset['rewards'].squeeze()
        dataset['terminals'] = dataset['terminals'].squeeze()
    else:
        seq_dataset = SequenceDataset(hdf5_path=dataset_path,
                                    obs_keys=OBS_KEYS,
                                    dataset_keys=("actions", "rewards", "dones"),
                                    hdf5_cache_mode="all",
                                    load_next_obs=True)
        dataset = process_robomimic_dataset(seq_dataset)
    ds = RoboD4RLDataset(env=None, num_data=args.num_data, custom_dataset=dataset)
    example_action = ds.dataset_dict['actions'][0][np.newaxis]
    env_fn = functools.partial(get_robomimic_env, dataset_path, example_action, args.env_name,
                               hard_reset=args.hard_reset, bootstrap_on_truncation=args.bootstrap_on_truncation)
    max_traj_len = ROBOMIMIC_ENV_TO_HORIZON_MAP[args.env_name]

    return ds, env_fn, max_traj_len



def main(_):
    args = FLAGS
    training.initialize_run(args)
    ds, env_fn, max_traj_len = prepare_environment(args)
    example_action = ds.dataset_dict["actions"][0]
    base_action_dim = example_action.shape[-1]
    np.random.seed(args.seed)
    env = env_fn()
    eval_env = env_fn() if args.eval_workers <= 1 else None
    learner_cls, kwargs, ds, observation_sample, action_sample = training.prepare_training(args, ds)
    agent = training.create_agent(args, learner_cls, kwargs, observation_sample, action_sample)
    replay_buffer = training.create_replay_buffer(
        args, agent, ds, observation_sample, action_sample, example_action,
    )
    training.run(
        args, agent, ds, env, eval_env, env_fn, max_traj_len, base_action_dim, replay_buffer,
    )


if __name__ == "__main__":
    app.run(main)
