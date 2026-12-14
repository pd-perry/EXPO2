"""Durable state for preemptible runs: checkpoints, dataset staging, replay shards.

Ported from expo_sampling/rlpd/persist.py. Every path accepts local or gs://.
The checkpoint covers the agent's rng and every flax TrainState field;
constants come back from create().
"""
import dataclasses

import io
import os
import re

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from etils import epath


def _train_states(agent):
    names = []
    for f in dataclasses.fields(agent):
        v = getattr(agent, f.name)
        if all(hasattr(v, a) for a in ("params", "step", "opt_state")):
            names.append(f.name)
    return tuple(names)


def _fix_gcs_stat():
    from etils.epath import backend, stat_utils

    cls = type(backend.fsspec_backend)
    if getattr(cls, "_mtime_coerced", False):
        return

    def stat(self, path):
        info = self.fs(path).info(path)
        mtime = info.get("mtime", 0.0)
        if hasattr(mtime, "timestamp"):
            mtime = mtime.timestamp()
        return stat_utils.StatResult(
            is_directory=info.get("type") == "directory",
            length=info.get("size"),
            mtime=int(mtime),
            owner=info.get("owner"),
            group=info.get("group"),
        )

    cls.stat = stat
    cls._mtime_coerced = True


def _fix_gcs_mkdir():
    from etils.epath import backend

    cls = type(backend.fsspec_backend)
    if getattr(cls, "_mkdir_marks", False):
        return

    def _wrap(orig):
        def mkdir(self, path, **kw):
            try:
                orig(self, path, **kw)
            except FileExistsError:
                if not kw.get("exist_ok", False):
                    raise
            fs = self.fs(path)
            if not fs.exists(path):
                fs.touch(f"{str(path).rstrip('/')}/.keep")

        return mkdir

    for name in ("mkdir", "makedirs"):
        setattr(cls, name, _wrap(getattr(cls, name)))
    cls._mkdir_marks = True


_GCS_PATCH_ERRORS = []
for _fix in (_fix_gcs_stat, _fix_gcs_mkdir):
    try:
        _fix()
    except Exception as e:
        _GCS_PATCH_ERRORS.append(f"{_fix.__name__} ({e})")


def _warn_if_gcs(path):
    if _GCS_PATCH_ERRORS and "://" in str(path):
        for err in _GCS_PATCH_ERRORS:
            print(f"[persist] could not apply {err}; gs:// may fail", flush=True)
        _GCS_PATCH_ERRORS.clear()


def _abs(path):
    p = str(path)
    return p if "://" in p else os.path.abspath(p)


def agent_state(agent):
    state = {"rng": np.asarray(agent.rng, dtype=np.uint32)}
    for name in _train_states(agent):
        ts = getattr(agent, name)
        item = {"params": ts.params, "step": np.asarray(ts.step, dtype=np.int32)}
        if ts.opt_state is not None:
            item["opt_state"] = ts.opt_state
        state[name] = item
    return state


def apply_state(agent, state):
    updates = {"rng": jnp.asarray(state["rng"], dtype=jnp.uint32)}
    for name in _train_states(agent):
        item = state[name]
        ts = getattr(agent, name).replace(
            params=jax.device_put(item["params"]), step=jnp.asarray(item["step"], dtype=jnp.int32)
        )
        if "opt_state" in item:
            ts = ts.replace(opt_state=jax.device_put(item["opt_state"]))
        updates[name] = ts
    return agent.replace(**updates)


_HAS_ARGS = hasattr(ocp, "args")


def manager(ckpt_dir, max_to_keep=1):
    _warn_if_gcs(ckpt_dir)
    d = epath.Path(_abs(ckpt_dir))
    d.mkdir(parents=True, exist_ok=True)
    options = ocp.CheckpointManagerOptions(max_to_keep=max_to_keep, create=True)
    if _HAS_ARGS:
        return ocp.CheckpointManager(d, options=options)
    return ocp.CheckpointManager(d, ocp.PyTreeCheckpointer(), options=options)


def save(mngr, step, agent, wait=False, **extra_state):
    state = {"agent": agent_state(agent), **extra_state}

    def _save():
        if _HAS_ARGS:
            mngr.save(step, args=ocp.args.StandardSave(state))
        else:
            mngr.save(step, state)

    try:
        _save()
    except FileExistsError:
        stale = epath.Path(mngr.directory) / str(step)
        print(f"[persist] step {step} exists from a dead run -> replacing {stale}", flush=True)
        stale.rmtree(missing_ok=True)
        if hasattr(mngr, "reload"):
            mngr.reload()
        _save()
    if wait:
        mngr.wait_until_finished()


def restore(mngr, agent, **extra_state):
    """Restore the agent and runner-owned state using their initial values as templates."""
    latest = mngr.latest_step()
    if latest is None:
        print("no checkpoint found -> fresh start", flush=True)
        return agent, 0, extra_state
    template = {"agent": agent_state(agent), **extra_state}
    if _HAS_ARGS:
        state = mngr.restore(latest, args=ocp.args.StandardRestore(template))
    else:
        state = mngr.restore(latest, items=template)
    print(f"RESUMED from checkpoint step {latest}", flush=True)
    agent = apply_state(agent, state.pop("agent"))
    return agent, latest + 1, state


def stage_local(path, cache_dir=None):
    """Copy a gs:// file to local disk (h5py cannot read gs://). The cache mirrors
    the bucket path, so same-named files of different tasks never collide."""
    if "://" not in str(path):
        return str(path)
    _warn_if_gcs(path)
    src = epath.Path(path)
    cache = epath.Path(
        cache_dir or os.path.join(os.environ.get("TMPDIR", "/tmp"), "method_data")
    )
    dst = cache / str(path).split("://", 1)[1]
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        print(f"[stage] using cached {dst}", flush=True)
        return str(dst)
    print(f"[stage] {src} -> {dst}", flush=True)
    tmp = dst.parent / f"{dst.name}.{os.getpid()}.partial"
    n = 0
    with src.open("rb") as fi, tmp.open("wb") as fo:
        while True:
            chunk = fi.read(1 << 24)
            if not chunk:
                break
            fo.write(chunk)
            n += len(chunk)
    tmp.replace(dst)
    print(f"[stage] staged {n / 1e9:.2f} GB", flush=True)
    return str(dst)


_SHARD_RE = re.compile(r"shard_(\d+)_(\d+)\.npz")


def _shard_name(lo, hi):
    return f"shard_{lo:09d}_{hi:09d}.npz"


def save_shards(buffer, shard_dir, every, cursor):
    _warn_if_gcs(shard_dir)
    d = epath.Path(_abs(shard_dir))
    while len(buffer) - cursor >= every:
        lo, hi = cursor, cursor + every
        payload = io.BytesIO()
        np.savez(payload, **{k: v[lo:hi] for k, v in buffer.dataset_dict.items()})
        d.mkdir(parents=True, exist_ok=True)
        (d / _shard_name(lo, hi)).write_bytes(payload.getvalue())
        cursor = hi
    return cursor


def load_shards(buffer, shard_dir):
    d = epath.Path(_abs(shard_dir))
    if not d.exists():
        return 0
    starts = {}
    for p in d.iterdir():
        m = _SHARD_RE.fullmatch(p.name)
        if m:
            starts[int(m.group(1))] = (int(m.group(2)), p)

    total = 0
    while total in starts:
        hi, p = starts[total]
        try:
            with np.load(io.BytesIO(p.read_bytes())) as z:
                arrs = {k: z[k] for k in z.files}
            if set(arrs) != set(buffer.dataset_dict):
                raise ValueError(f"keys {sorted(arrs)} != buffer keys")
            for k, v in arrs.items():
                if v.shape[0] != hi - total:
                    raise ValueError(f"{k} has {v.shape[0]} rows, expected {hi - total}")
                buffer.dataset_dict[k][total:hi] = v
        except Exception as e:
            print(f"[buffer] stopping at unusable {p.name}: {e}", flush=True)
            break
        total = hi

    if total:
        buffer._size = total
        buffer._insert_index = total % buffer._capacity
        print(f"[buffer] restored {total} transitions from {d}", flush=True)
    return total


def mark_resume_boundary(buffer, shard_dir):
    """End the restored primitive sequence without changing its bootstrap mask."""
    size = len(buffer)
    if buffer.dataset_dict["dones"][size - 1]:
        return
    d = epath.Path(_abs(shard_dir))
    lo, path = next(
        (int(m[1]), p) for p in d.iterdir()
        if (m := _SHARD_RE.fullmatch(p.name)) and int(m[2]) == size
    )
    arrays = {k: v[lo:size] for k, v in buffer.dataset_dict.items()}
    arrays["dones"] = arrays["dones"].copy()
    arrays["dones"][-1] = True
    payload = io.BytesIO()
    np.savez(payload, **arrays)
    tmp = path.parent / f"{path.name}.{os.getpid()}.partial"
    tmp.write_bytes(payload.getvalue())
    tmp.replace(path)
    buffer.dataset_dict["dones"][size - 1] = True
