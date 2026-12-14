import gym
import numpy as np
import multiprocessing as mp
import os
import time
import jax.numpy as jnp
import jax


class SamplerPolicy(object):
    def __init__(self, agent, offline=False):
        self.agent = agent
        self.offline = offline

    def update_params(self, params):
        return self

    def __call__(self, observations, deterministic=False, add_noise=0.0, **kwargs):
        action_fn = self.agent.eval_actions
        if self.offline:
            action_fn = getattr(self.agent, "eval_offline_actions", action_fn)
        actions = action_fn(observations)
        if isinstance(actions, tuple):
            actions, self.agent = actions
        assert jnp.all(jnp.isfinite(actions))
        return np.asarray(jax.device_get(actions))


def _run_episode(env, policy, max_traj_length, chunk_size, seed=None, inference_times=None):
    """One episode. Each policy query returns an action chunk
    (chunk_size * action_dim,) that is executed open-loop in the env."""
    observations, actions, rewards, next_observations, dones = [], [], [], [], []
    successes = []
    observation = env.reset(seed=seed)
    env_steps = 0
    traj_done = False
    while env_steps < max_traj_length and not traj_done:
        start = time.perf_counter()
        chunk = policy(observation)
        if inference_times is not None:
            inference_times.append(time.perf_counter() - start)
        chunk = np.asarray(chunk).reshape(chunk_size, -1)
        for k in range(chunk_size):
            next_observation, reward, done, info = env.step(chunk[k])
            if info and 'success' in info:
                successes.append(info["success"])
            observations.append(observation)
            actions.append(chunk[k])
            rewards.append(reward)
            dones.append(done)
            next_observations.append(next_observation)
            observation = next_observation
            env_steps += 1
            if done:
                traj_done = True
                break
            if env_steps >= max_traj_length:
                break
    return {
        'observations': np.array(observations, dtype=np.float32),
        'actions': np.array(actions, dtype=np.float32),
        'rewards': np.array(rewards, dtype=np.float32),
        'next_observations': np.array(next_observations, dtype=np.float32),
        'dones': np.array(dones, dtype=np.float32),
        'successes': np.array(successes, dtype=np.float32),
    }


def _eval_worker(process_id, seeds, env_fn, n_trajs, max_traj_length, chunk_size,
                 obs_queue, act_queue, terminal_queue):
    """Spawned (not forked: the trainer's TPU/wandb threads make forked children
    deadlock on inherited locks) eval worker. Builds its own env from the
    picklable env_fn and never touches jax. Always posts a terminal message,
    even on a crash, so the parent cannot wait forever."""
    import traceback
    trajs = []
    try:
        env = env_fn()

        def policy(observation):
            obs_queue.put((process_id, observation))
            return act_queue.get()

        for traj_idx in range(n_trajs):
            obs_queue.put((process_id, None))
            act_queue.get()
            np.random.seed(seeds[traj_idx])
            trajs.append(_run_episode(env, policy, max_traj_length, chunk_size, seed=seeds[traj_idx]))
    except Exception:
        traceback.print_exc()
    finally:
        terminal_queue.put((process_id, trajs))


class QueueTrajSampler(object):
    """Environments step in n_workers spawned processes while this process
    serves policy actions one observation at a time."""

    STALL_S = 900

    def __init__(self, env_fn, max_traj_length=1000, seed=1, chunk_size=1):
        self.env_fn = env_fn
        self.max_traj_length = max_traj_length
        self.seed = seed * 10000
        self.chunk_size = chunk_size

    def sample(self, policy, n_trajs, n_workers=None, inference_times=None):
        ctx = mp.get_context("spawn")
        if n_workers is None:
            n_workers = mp.cpu_count() // 2
        n_workers = max(1, min(n_workers, n_trajs, mp.cpu_count()))
        per_worker = [n_trajs // n_workers + (1 if i < n_trajs % n_workers else 0) for i in range(n_workers)]

        terminal_queue = ctx.Queue()
        obs_qs = {i: ctx.Queue() for i in range(n_workers)}
        act_qs = {i: ctx.Queue() for i in range(n_workers)}
        # Children re-import the training module, and any import-time jax call
        # would try to open the chip this process already holds (vfio busy).
        saved = os.environ.get("JAX_PLATFORMS")
        os.environ["JAX_PLATFORMS"] = "cpu"
        try:
            processes = {}
            for i in range(n_workers):
                seeds = list(range(self.seed + sum(per_worker[:i]), self.seed + sum(per_worker[:i + 1])))
                processes[i] = ctx.Process(
                    target=_eval_worker,
                    args=(i, seeds, self.env_fn, per_worker[i], self.max_traj_length,
                          self.chunk_size, obs_qs[i], act_qs[i], terminal_queue),
                    daemon=True,
                )
                processes[i].start()
        finally:
            if saved is None:
                os.environ.pop("JAX_PLATFORMS", None)
            else:
                os.environ["JAX_PLATFORMS"] = saved

        policies = {pid: policy for pid in processes}
        all_trajs = []
        dead_since = {}
        last_progress = time.time()
        while processes:
            while not terminal_queue.empty():
                pid, trajs = terminal_queue.get()
                all_trajs.extend(trajs)
                if pid in processes:
                    processes[pid].join(timeout=30)
                    del processes[pid]
                obs_qs.pop(pid, None); act_qs.pop(pid, None); dead_since.pop(pid, None)
                last_progress = time.time()
            served = False
            for pid, q in list(obs_qs.items()):
                if pid not in processes or q.empty():
                    continue
                served = True
                _, observation = q.get()
                if observation is None:
                    act_qs[pid].put(None)
                else:
                    start = time.perf_counter()
                    actions = policies[pid](observation)
                    if inference_times is not None:
                        inference_times.append(time.perf_counter() - start)
                    act_qs[pid].put(actions)
            if served:
                last_progress = time.time()
            else:
                now = time.time()
                for pid, p in list(processes.items()):
                    if p.is_alive():
                        dead_since.pop(pid, None)
                    elif now - dead_since.setdefault(pid, now) > 60:
                        print(f"[eval] worker {pid} died without result", flush=True)
                        del processes[pid]
                        obs_qs.pop(pid, None); act_qs.pop(pid, None); dead_since.pop(pid, None)
                if now - last_progress > self.STALL_S:
                    for p in processes.values():
                        p.terminate()
                    raise RuntimeError(f"eval workers made no progress for {self.STALL_S}s")
                time.sleep(0.001)
        if not all_trajs:
            raise RuntimeError("all eval workers died without producing episodes")
        return all_trajs


def evaluate_robo(agent, env: gym.Env, num_episodes: int, max_traj_len: int, save_video: bool = False,
                  return_trajs=False, chunk_size: int = 1, num_workers: int = 1, env_fn=None,
                  offline: bool = False):
    """Evaluate through environment rollouts.

    offline=True selects eval_offline_actions for the pretraining policy when
    available, falling back to eval_actions. Evaluation still runs the environment.
    """
    sampler_policy = SamplerPolicy(agent, offline=offline)
    inference_times = []
    if num_workers > 1 and env_fn is not None:
        trajs = QueueTrajSampler(env_fn, max_traj_len, chunk_size=chunk_size).sample(
            sampler_policy, num_episodes, n_workers=num_workers, inference_times=inference_times
        )
    else:
        trajs = []
        rng_state = np.random.get_state()
        for ep in range(num_episodes):
            np.random.seed(10000 + ep)
            trajs.append(_run_episode(env, sampler_policy, max_traj_len, chunk_size,
                                      seed=10000 + ep, inference_times=inference_times))
        np.random.set_state(rng_state)

    info = {"return": np.mean([np.sum(t['rewards']) for t in trajs]),
            "length": np.mean([len(t['rewards']) for t in trajs])}
    if len(inference_times) > 1:
        info["inference_ms"] = 1000 * np.mean(inference_times[1:])
    if len(trajs[0]['successes']):
        info["success"] = np.mean([np.any(t['successes']) for t in trajs])
    if return_trajs:
        return trajs, info
    return info
