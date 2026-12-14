"""Train on OCBench CPU environments with state observations."""
import os

# Set before importing the shared trainer, which imports wandb.
os.environ.setdefault("WANDB__SERVICE_WAIT", "300")

import numpy as np
import ocbench
from absl import app, flags

from expo import persist, training, training_flags
from expo.agents.sac.expo_learner import EXPOBaseLearner
from expo.data.ocbench_datasets import OCBENCH_ENV_KEYS, make_ocbench_env_and_dataset

FLAGS = training_flags.FLAGS
flags.adopt_module_key_flags(training_flags)


def prepare_environment(args):
    """Select OCBench data and environment using environment flags only."""
    if args.env_name not in OCBENCH_ENV_KEYS:
        raise ValueError(f"Unsupported environment: {args.env_name!r}. "
                         "Expected an OCBench environment.")
    _, backend, env_kwargs, max_traj_len = ocbench.parse_env_spec(args.env_name)
    if backend != "cpu":
        raise NotImplementedError("OCBench GPU training is not implemented.")
    if env_kwargs.get("ob_type", "states") != "states":
        raise NotImplementedError("OCBench visual observations are not implemented.")
    dataset_path = persist.stage_local(args.dataset_path) if args.dataset_path else ""
    ds, env_fn = make_ocbench_env_and_dataset(
        args.env_name, dataset_path, num_data=args.num_data,
        seed=args.seed, ckpt_dir=args.ckpt_dir,
    )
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
    ds.seed(args.seed)
    if issubclass(learner_cls, EXPOBaseLearner):
        kwargs.update(action_low=env.action_space.low, action_high=env.action_space.high)
    agent = training.create_agent(args, learner_cls, kwargs, observation_sample, action_sample)
    replay_buffer = training.create_replay_buffer(
        args, agent, ds, observation_sample, action_sample, example_action,
    )
    training.run(
        args, agent, ds, env, eval_env, env_fn, max_traj_len, base_action_dim, replay_buffer,
    )


if __name__ == "__main__":
    app.run(main)
