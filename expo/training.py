"""Shared robotics training phases and explicit online rollout modes."""

import sys
import time

import jax
import numpy as np
import tqdm
import wandb
from etils import epath

from expo import persist
from expo.agents import EXPO2Learner, EXPOLearner
from expo.agents.sac.expo_learner import EXPOBaseLearner
from expo.data import RoboReplayBuffer
from expo.data.utils import ChunkedDataset
from expo.evaluation import evaluate_robo


def initialize_run(args):
    """Initialize logging before an entry prepares its data and environments."""
    assert args.offline_ratio >= 0.0 and args.offline_ratio <= 1.0
    run_name = args.run_name or None
    wandb.init(
        project=args.project_name,
        entity=args.wandb_entity or None,
        name=run_name,
        id=run_name,
        resume="allow" if run_name else None,
    )
    wandb.config.update(args, allow_val_change=True)


def prepare_training(args, ds):
    """Prepare chunked inputs and learner arguments without creating the learner."""
    example_observation = ds.dataset_dict["observations"][0][np.newaxis]
    base_discount = float(args.config.discount)
    kwargs = dict(args.config)
    model_cls = kwargs.pop("model_cls")
    learner_cls = globals()[model_cls]
    if args.chunk_size > 1:
        ds = ChunkedDataset(ds.dataset_dict, args.chunk_size, base_discount)
        example_action_chunk = ds.sample(1, indx=np.array([0]))["actions"]
    else:
        ds.dataset_dict["discounts"] = np.full(len(ds), base_discount, dtype=np.float32)
    if not isinstance(ds, ChunkedDataset):
        example_action_chunk = ds.dataset_dict["actions"][0][np.newaxis]

    observation_sample = example_observation.squeeze()
    action_sample = example_action_chunk.squeeze()
    return learner_cls, kwargs, ds, observation_sample, action_sample


def create_agent(args, learner_cls, kwargs, observation_sample, action_sample):
    """Create a learner from inputs and options prepared by the entry."""
    return learner_cls.create(args.seed, observation_sample, action_sample, **kwargs)


def create_replay_buffer(args, agent, ds, observation_sample, action_sample, example_action):
    """Allocate replay with the original primitive/chunk shapes and dtypes."""
    if args.offline_only:
        return None
    base_discount = float(args.config.discount)
    replay_buffer = RoboReplayBuffer(
        observation_sample,
        example_action.reshape(-1) if args.per_step_updates else action_sample,
        args.max_steps,
        chunk_size=args.chunk_size if args.per_step_updates else None,
        discount=base_discount,
    )
    replay_buffer.seed(args.seed)
    return replay_buffer


def run(args, agent, ds, env, eval_env, env_fn, max_traj_len, base_action_dim, replay_buffer):
    """Train prepared components without depending on a benchmark or environment name."""
    base_discount = float(args.config.discount)
    agent, start_step, mngr, shard_dir, buffer_cursor, timing = restore_training(
        args, agent, replay_buffer
    )
    agent = pretrain(args, agent, ds, eval_env, env_fn, max_traj_len, start_step, mngr, timing)
    if args.offline_only:
        return

    if args.per_step_updates:
        mode = "per_step"
    else:
        mode = "chunk"
    train_online(
        args,
        agent,
        ds,
        env,
        eval_env,
        env_fn,
        max_traj_len,
        replay_buffer,
        base_action_dim,
        base_discount,
        start_step,
        mngr,
        shard_dir,
        buffer_cursor,
        timing,
        mode=mode,
    )
    if mngr is not None:
        mngr.wait_until_finished()


def restore_training(args, agent, replay_buffer):
    """Restore the model and replay before choosing the offline update range."""
    timing = dict(total_s=0.0, inference_s=0.0, env_data_s=0.0, update_s=0.0, env_steps=0)
    mngr = (
        persist.manager(args.ckpt_dir, max_to_keep=args.checkpoint_max_to_keep or None)
        if args.ckpt_dir
        else None
    )
    start_step = 0
    if mngr is not None:
        agent, start_step, extra_state = persist.restore(mngr, agent, timing=timing)
        timing = extra_state["timing"]
    shard_dir = ""
    buffer_cursor = 0
    if not args.offline_only:
        shard_dir = args.ckpt_dir.rstrip("/") + "_buffer" if args.ckpt_dir else ""
        if mngr is not None and not start_step and any(epath.Path(shard_dir).glob("shard_*.npz")):
            raise RuntimeError(f"Replay shards exist without a model checkpoint: {shard_dir}")
        buffer_cursor = (
            persist.load_shards(replay_buffer, shard_dir) if mngr is not None and start_step else 0
        )
        if start_step and buffer_cursor != start_step - 1:
            raise RuntimeError(
                f"Checkpoint/replay mismatch: model_step={start_step - 1}, "
                f"replay_transitions={buffer_cursor}, "
                f"checkpoint={args.ckpt_dir}, replay={shard_dir}"
            )
        # The env resets on resume; persist a boundary before appending new transitions.
        if args.per_step_updates and buffer_cursor:
            persist.mark_resume_boundary(replay_buffer, shard_dir)
    return agent, start_step, mngr, shard_dir, buffer_cursor, timing


def pretrain(args, agent, ds, eval_env, env_fn, max_traj_len, start_step, mngr, timing):
    """Run the original offline phase, including its evaluation and save schedule."""
    # BC checkpoints count completed updates; online resumes skip pretraining.
    pretrain_start = max(0, start_step - 1) if args.offline_only else 0
    pretrain_steps = args.pretrain_steps if args.offline_only or not start_step else 0
    for i in tqdm.tqdm(range(pretrain_start, pretrain_steps), smoothing=0.1, disable=not args.tqdm):
        offline_batch = ds.sample((args.bc_batch_size or args.batch_size) * args.utd_ratio)
        batch = dict(offline_batch)

        agent, update_info = agent.update_offline(
            batch, args.utd_ratio, args.pretrain_q, args.pretrain_edit
        )
        update_step = i + 1

        if update_step % args.log_interval == 0:
            for k, v in update_info.items():
                wandb.log({f"offline-training/{k}": v}, step=update_step)

        if update_step % args.offline_eval_interval == 0 or (
            args.offline_only and update_step == pretrain_steps
        ):
            eval_agent = agent
            if args.offline_only and isinstance(agent, EXPOBaseLearner):
                eval_agent = agent.replace(
                    target_actor=agent.target_actor.replace(params=agent.actor.params)
                )
            eval_info = evaluate_robo(
                eval_agent,
                eval_env,
                max_traj_len=max_traj_len,
                num_episodes=args.eval_episodes,
                chunk_size=args.chunk_size,
                num_workers=args.eval_workers,
                env_fn=env_fn,
                offline=True,
            )

            for k, v in eval_info.items():
                wandb.log({f"offline-evaluation/{k}": v}, step=update_step)

        if (
            args.offline_only
            and mngr is not None
            and (
                update_step % args.offline_checkpoint_interval == 0 or update_step == pretrain_steps
            )
        ):
            persist.save(mngr, update_step, agent, wait=True, timing=timing)
    return agent


def combine(one_dict, other_dict):
    combined = {}

    for k in one_dict.keys() & other_dict.keys():
        v = one_dict[k]
        if isinstance(v, dict):
            combined[k] = combine(v, other_dict[k])
        else:
            tmp = np.empty((v.shape[0] + other_dict[k].shape[0], *v.shape[1:]), dtype=v.dtype)
            paired = min(v.shape[0], other_dict[k].shape[0])
            tmp[: 2 * paired : 2] = v[:paired]
            tmp[1 : 2 * paired : 2] = other_dict[k][:paired]
            tmp[2 * paired :] = np.concatenate([v[paired:], other_dict[k][paired:]])
            combined[k] = tmp

    return combined


def _log_training(args, i, chunk_done, info, update_info, timing):
    metrics = {}
    if chunk_done and info is not None and "episode" in info:
        metrics.update(info["episode"])
    if update_info is not None and i % args.log_interval == 0:
        metrics.update(update_info)
    if i % args.log_interval == 0 or i == args.max_steps:
        metrics.update({f"timing/{k}": v for k, v in timing.items() if k != "env_steps"})
        metrics["timing/env_steps_per_s"] = timing["env_steps"] / timing["total_s"]
    if metrics:
        wandb.log({f"training/{k}": v for k, v in metrics.items()}, step=i + args.pretrain_steps)


def _evaluate_online(args, i, agent, eval_env, env_fn, max_traj_len):
    eval_info = evaluate_robo(
        agent,
        eval_env,
        max_traj_len=max_traj_len,
        num_episodes=args.eval_episodes,
        save_video=args.save_video,
        chunk_size=args.chunk_size,
        num_workers=args.eval_workers,
        env_fn=env_fn,
    )

    for k, v in eval_info.items():
        wandb.log({f"evaluation/{k}": v}, step=i + args.pretrain_steps)
    print(f"eval step {i}: {eval_info}", flush=True)


def train_online(
    args,
    agent,
    ds,
    env,
    eval_env,
    env_fn,
    max_traj_len,
    replay_buffer,
    base_action_dim,
    base_discount,
    start_step,
    mngr,
    shard_dir,
    buffer_cursor,
    timing,
    *,
    mode,
):
    """Train online with explicit per-step and chunk rollout semantics."""
    if mode not in ("per_step", "chunk"):
        raise ValueError(f"Unsupported online mode: {mode}")
    observation = env.reset(seed=args.seed)
    if mode == "per_step":
        action_queue = []
    jax.block_until_ready(agent)
    for i in tqdm.tqdm(range(start_step, args.max_steps + 1), smoothing=0.1, disable=not args.tqdm):
        if i == args.crash_at:
            print(f"crash_at={i}: exiting to test resume", flush=True)
            sys.exit(3)
        train_start = time.perf_counter()
        env_data_start = train_start
        update_elapsed = 0.0
        update_info = None
        skip_sampling = mode == "per_step" and bool(action_queue)
        if not skip_sampling:
            if i < args.start_training:
                (action, agent) = agent.sample_random_actions(
                    observation, (args.chunk_size * base_action_dim,)
                )
            else:
                (action, agent) = agent.sample_actions(observation)
                action = np.asarray(action)
            jax.block_until_ready((action, agent))
            env_data_start = time.perf_counter()
            timing["inference_s"] += env_data_start - train_start
        if mode == "per_step":
            if not skip_sampling:
                action_queue = list(action.reshape(args.chunk_size, base_action_dim))
            action = action_queue.pop(0)
            (next_observation, reward, done, info) = env.step(action)
            timing["env_steps"] += 1
            # Preserve scalar promotion from the single-step chunk accumulation.
            chunk_reward = 0.0 + 1.0 * reward
            disc = 1.0 * base_discount
            chunk_done = bool(done)
            if not chunk_done or (info is not None and "TimeLimit.truncated" in info):
                mask = 1.0
            else:
                mask = 0.0
            replay_buffer.insert(
                dict(
                    observations=observation,
                    actions=action,
                    rewards=chunk_reward,
                    discounts=disc,
                    masks=mask,
                    dones=chunk_done,
                    next_observations=next_observation,
                )
            )
        elif mode == "chunk":
            execution_size = args.chunk_size
            chunk = action.reshape(execution_size, base_action_dim)
            chunk_reward = 0.0
            disc = 1.0
            chunk_done = False
            info = None
            for k in range(execution_size):
                (next_observation, reward, done, info) = env.step(chunk[k])
                timing["env_steps"] += 1
                chunk_reward += disc * reward
                disc *= base_discount
                if done:
                    chunk_done = True
                    break
            if not chunk_done or (info is not None and "TimeLimit.truncated" in info):
                mask = 1.0
            else:
                mask = 0.0
            replay_buffer.insert(
                dict(
                    observations=observation,
                    actions=action,
                    rewards=chunk_reward,
                    discounts=disc,
                    masks=mask,
                    dones=chunk_done,
                    next_observations=next_observation,
                )
            )
        else:
            raise ValueError(f"Unsupported online mode: {mode}")
        observation = next_observation
        if chunk_done:
            observation = env.reset()
            if mode == "per_step":
                action_queue.clear()

        ready_to_update = i >= args.start_training
        if mode == "per_step" and ready_to_update:
            ready_to_update = (
                len(replay_buffer) >= args.chunk_size
                or np.any(replay_buffer.dataset_dict["dones"][: len(replay_buffer)])
            )
        if ready_to_update:
            total = args.batch_size * args.utd_ratio
            if mode == "per_step":
                online_batch_size = int(total * (1 - args.offline_ratio))
                online_batch = replay_buffer.sample_sequences(online_batch_size)
                offline_batch = ds.sample(total - online_batch_size)
                batch = combine(offline_batch, online_batch)
            elif mode == "chunk":
                online_batch_size = int(total * (1 - args.offline_ratio))
                online_batch = replay_buffer.sample(online_batch_size)
                offline_batch = ds.sample(total - online_batch_size)
                batch = combine(offline_batch, online_batch)
            else:
                raise ValueError(f"Unsupported online mode: {mode}")
            update_start = time.perf_counter()
            (agent, update_info) = agent.update(batch, args.utd_ratio)
            jax.block_until_ready((agent, update_info))
            update_elapsed = time.perf_counter() - update_start
        train_end = time.perf_counter()
        timing["update_s"] += update_elapsed
        timing["env_data_s"] += train_end - env_data_start - update_elapsed
        timing["total_s"] += train_end - train_start
        _log_training(args, i, chunk_done, info, update_info, timing)
        if i % args.eval_interval == 0:
            _evaluate_online(args, i, agent, eval_env, env_fn, max_traj_len)
        if mngr is not None and i > start_step and (i % args.preempt_every == 0):
            buffer_cursor = persist.save_shards(
                replay_buffer, shard_dir, args.preempt_every, buffer_cursor
            )
            persist.save(mngr, i, agent, timing=timing)
