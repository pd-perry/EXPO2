<h1 align="center">EXPO2: Performant Expressive Policy RL That Works Out of the Box</h1>

<p align="center">
  <a href="https://arxiv.org/pdf/2612.09497"><strong>Paper</strong></a>
  &nbsp;·&nbsp;
  <a href="https://word-downloadable-ended-handy.trycloudflare.com/"><strong>Project Page</strong></a>
</p>

EXPO2 improves expressive policies with independent edit–critic pairs and a
shared generative base policy. Each pair proposes an action, and cross-critic
selection chooses among their proposals to reduce overestimation.

![EXPO2 and baseline learning curves on ten OCBench and Robomimic tasks](figures/10-task-comparison.svg)

## Installation

Use a separate environment for each benchmark. The environment files target
Linux with an NVIDIA GPU or Google Cloud TPU; simulation runs on the CPU.
Run the commands below from the repository root.

### OCBench

```bash
conda env create -f environment-ocbench.yml
conda activate expo-ocbench
```

For TPU training, use `environment-ocbench-tpu.yml` and activate
`expo-ocbench-tpu` instead. The OCBench script uses CPU-based,
state-observation environments on both accelerator types.

### Robomimic

```bash
conda env create -f environment-robomimic.yml
conda activate expo
```

For TPU training, use `environment-robomimic-tpu.yml` and activate `expo-tpu`
instead.

The GPU environments install the CUDA 12 JAX runtime. Robomimic uses MuJoCo
2.3.2, while OCBench uses MuJoCo 3.17.0; keep their environments separate.

## Experiments

Example scripts are provided in [`scripts/`](scripts). Each invocation trains one
task with one seed. Set `TASK`, `SEED`, and `DATA_ROOT` at the top of each script.
The scripts include the settings for the main EXPO2 experiments.

Runs are logged to Weights & Biases. Set `WANDB_ENTITY` to choose an account or
team; otherwise the scripts use the account's default entity.

### OCBench

[`train_ocbench.py`](train_ocbench.py) trains on OCBench Lite state observations.

Download the Lite training datasets from the
[official OCBench dataset repository](https://huggingface.co/datasets/seohongpark/ocbench).
Set `DATA_ROOT` in [scripts/ocbench.sh](scripts/ocbench.sh) to the directory
containing `lite/`. With the default `DATA_ROOT="./data/ocbench"`, the layout is:

```text
data/ocbench/lite/
├── switch-lite-3x3-task1-v0/*.npz
├── switch-lite-4x4-task1-v0/*.npz
├── hanoi-lite-single-task1-v0/*.npz
├── chamber-lite-easy-task1-v0/*.npz
├── block-lite-single-task1-v0/*.npz
└── block-lite-double-task1-v0/*.npz
```

Keep all training shards for each task. Action normalization is fitted on the
full training dataset before selecting the demonstration subset. Files ending in
`-val.npz` are excluded by the loader.

| `TASK` | Demonstrations used | Base policy |
| --- | ---: | --- |
| `switch_3x3` | All | DDPM |
| `switch_4x4` | 15,000 | DDPM |
| `hanoi_single` | All | DDPM |
| `chamber_easy` | 1,000 | DDPM |
| `block_single` | All | DDPM |
| `block_double` | All | OCBench FBC |

Edit `TASK`, `SEED`, and `DATA_ROOT` in [scripts/ocbench.sh](scripts/ocbench.sh),
then run from the repository root in the OCBench environment:

```bash
bash scripts/ocbench.sh
```

The script trains for 500,000 environment steps with action chunk size 5 and
evaluates every 10,000 steps.

### Robomimic

[`train_robo.py`](train_robo.py) trains on Robomimic state observations.

Download the **proficient-human (PH), low-dimensional** datasets for Lift, Can,
Square, and Tool Hang from the
[Robomimic dataset page](https://robomimic.github.io/docs/v0.3/datasets/robomimic_v0.1.html).
Use the `low_dim_v141.hdf5` files. Set `DATA_ROOT` in
[scripts/robomimic.sh](scripts/robomimic.sh) to their parent directory:

```text
robomimic/datasets/
├── lift/ph/low_dim_v141.hdf5
├── can/ph/low_dim_v141.hdf5
├── square/ph/low_dim_v141.hdf5
└── tool_hang/ph/low_dim_v141.hdf5
```

When calling `train_robo.py` directly, provide `--env_name` and `--dataset_path`.
The example script sets both.

| `TASK` | Demonstrations used |
| --- | ---: |
| `lift` | 5 |
| `can` | 50 |
| `square` | 100 |
| `tool_hang` | All (200) |

Edit `TASK`, `SEED`, and `DATA_ROOT` in [scripts/robomimic.sh](scripts/robomimic.sh),
then run from the repository root in the Robomimic environment:

```bash
bash scripts/robomimic.sh
```

The script trains for 300,000 environment steps with action chunk size 1,
`N=8`, and evaluation every 25,000 steps. Timeouts use mask 0
(`bootstrap_on_truncation=False`).

## Configuration

The main scripts use
[`configs/expo2_config.py`](configs/expo2_config.py).
Set options with `--config.<option>=<value>`:

| Option | Default | Description |
| --- | --- | --- |
| `N` | `32` | Number of actions sampled from the base policy; each editor edits all `N` actions. |
| `num_edit_policies` | `3` | Number of independent editor–critic pairs. |
| `edit_action_scales` | `(0.05, 0.05, 0.05)` | Edit scale for each editor; provide one value per editor. |
| `num_qs` | `10` | Number of critics per editor. |
| `num_min_qs` | `2` | Number of critics sampled for minimum-Q scoring and TD backups. |
| `selection_mode` | `own_reuse` | Each pair nominates a candidate; the same critic subsets are reused to select among nominees. |
| `base_policy_type` | `ddpm` | Base policy: `ddpm` or `ocbench_fbc`. |

## Acknowledgments

This code builds on [EXPO](https://github.com/pd-perry/EXPO). The FBC base policy
implementation is adapted from [OCBench](https://github.com/seohongpark/ocbench).

## Citation

```bibtex
@misc{dong2026expo2performantexpressivepolicy,
      title={EXPO2: Performant Expressive Policy RL That Works Out of the Box},
      author={Perry Dong and Kevin On and Junik Bae and Dorsa Sadigh and Chelsea Finn},
      year={2026},
      eprint={2612.09497},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.09497},
}
```
