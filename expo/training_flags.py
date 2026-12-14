"""Shared command-line flags for the Robomimic and OCBench training entries."""

from absl import flags
from ml_collections import config_flags

FLAGS = flags.FLAGS

flags.DEFINE_string("project_name", "expo", "wandb project name.")
flags.DEFINE_string("wandb_entity", "", "wandb entity (team or user); empty uses the account default.")
flags.DEFINE_string("env_name", None, "Robomimic task name (e.g. square), or OCBench environment ID.")
flags.mark_flag_as_required("env_name")
flags.DEFINE_float("offline_ratio", 0.5, "Offline ratio.")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_integer("eval_episodes", 100, "Number of episodes used for evaluation.")
flags.DEFINE_integer("log_interval", 1000, "Logging interval.")
flags.DEFINE_integer("eval_interval", 10000, "Eval interval.")
flags.DEFINE_integer("offline_eval_interval", 50000, "Eval interval.")
flags.DEFINE_integer("batch_size", 256, "Mini batch size.")
flags.DEFINE_integer("bc_batch_size", None, "Offline pretraining batch size; defaults to batch_size.")
flags.DEFINE_integer("max_steps", int(1e6), "Number of training steps.")
flags.DEFINE_integer(
    "start_training", int(1e4), "Number of training steps to start training."
)
flags.DEFINE_integer(
    "num_data", 0, "Number of demonstrations to use; 0 uses all demonstrations."
)
flags.DEFINE_string("dataset_dir", "ph", "Robomimic dataset type (ph/mh) or custom pickle path; OCBench scripts use ocbench.")
flags.DEFINE_integer("pretrain_steps", 0, "Number of offline updates.")
flags.DEFINE_boolean("offline_only", False, "Train offline and exit without online training.")
flags.DEFINE_integer("offline_checkpoint_interval", 5000, "Save every N offline updates in offline_only mode; also save the last update.")
flags.DEFINE_boolean("tqdm", True, "Use tqdm progress bar.")
flags.DEFINE_boolean("save_video", False, "Save videos during evaluation.")
flags.DEFINE_boolean("hard_reset", False, "Use hard resets for Robomimic environments.")
flags.DEFINE_boolean("bootstrap_on_truncation", False, "Bootstrap at Robomimic timeouts; other environments are unchanged.")
flags.DEFINE_integer("utd_ratio", 1, "Update to data ratio.")
flags.DEFINE_boolean(
    "pretrain_edit", False, "Whether to pretrain edit policy."
)
flags.DEFINE_boolean(
    "pretrain_q", False, "Whether to pretrain Q-function."
)
flags.DEFINE_integer(
    "chunk_size", 1, "Action chunk size H. The policy and Q operate on H*action_dim "
    "chunks; the env executes each chunk open-loop. 1 = no chunking."
)
flags.DEFINE_boolean(
    "per_step_updates", False,
    "Store env transitions, sample overlapping chunks, and update after each env step. "
    "Online step limits and intervals count env steps in this mode."
)
flags.DEFINE_string("run_name", "", "Stable wandb run id, so a resume continues it.")
flags.DEFINE_string("ckpt_dir", "", "Preempt checkpoint dir (local or gs://); empty disables resume.")
flags.DEFINE_integer("checkpoint_max_to_keep", 1, "Number of checkpoints to keep; 0 keeps all.")
flags.DEFINE_integer("preempt_every", 5000, "Save preempt checkpoint + buffer shards every N steps.")
flags.DEFINE_string("dataset_path", "", "Dataset HDF5 or OCBench NPZ file/directory; files may also use gs://.")
flags.DEFINE_integer("eval_workers", 8, "Spawned env processes for evaluation; <=1 runs in-process.")
flags.DEFINE_integer("crash_at", -1, "Exit at this step, to test resume.")

config_flags.DEFINE_config_file(
    "config",
    "configs/expo_config.py",
    "File path to the training hyperparameter configuration.",
    lock_config=False,
)

