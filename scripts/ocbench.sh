#!/usr/bin/env bash
set -e

# Run from the repository root. Choose a task and seed below.
# Tasks: switch_3x3, switch_4x4, hanoi_single, chamber_easy, block_single, block_double.
TASK="switch_3x3"
SEED=1
DATA_ROOT="./data/ocbench"  # Contains lite/<dataset name>/ training shards.

BASE_POLICY_TYPE="ddpm"
case "$TASK" in
    switch_3x3)
        ENV_NAME="switch-cpu-lite-3x3-task1-v0"
        NUM_DATA=0
        ;;
    switch_4x4)
        ENV_NAME="switch-cpu-lite-4x4-task1-v0"
        NUM_DATA=15000
        ;;
    hanoi_single)
        ENV_NAME="hanoi-cpu-lite-single-task1-v0"
        NUM_DATA=0
        ;;
    chamber_easy)
        ENV_NAME="chamber-cpu-lite-easy-task1-v0"
        NUM_DATA=1000
        ;;
    block_single)
        ENV_NAME="block-cpu-lite-single-task1-v0"
        NUM_DATA=0
        ;;
    block_double)
        ENV_NAME="block-cpu-lite-double-task1-v0"
        NUM_DATA=0
        BASE_POLICY_TYPE="ocbench_fbc"
        ;;
    *)
        echo "Unsupported task: $TASK" >&2
        exit 1
        ;;
esac

# num_data=0 uses all demonstrations. Dataset names omit "-cpu".
XLA_PYTHON_CLIENT_PREALLOCATE=false python train_ocbench.py \
    --env_name="$ENV_NAME" \
    --seed="$SEED" \
    --dataset_dir=ocbench \
    --dataset_path="$DATA_ROOT/lite/${ENV_NAME/-cpu/}" \
    --num_data="$NUM_DATA" \
    --chunk_size=5 \
    --per_step_updates=True \
    --batch_size=256 \
    --utd_ratio=20 \
    --offline_ratio=0.5 \
    --pretrain_steps=0 \
    --start_training=5000 \
    --max_steps=500000 \
    --eval_interval=10000 \
    --eval_episodes=100 \
    --eval_workers=8 \
    --tqdm=False \
    --config=configs/expo2_config.py \
    --config.base_policy_type="$BASE_POLICY_TYPE" \
    --config.hidden_dims="(256, 256, 256)" \
    --config.num_qs=10 \
    --config.num_min_qs=2 \
    --config.discount=0.99 \
    --config.actor_lr=3e-4 \
    --config.decay_steps=3000000 \
    --config.N=32 \
    --config.num_edit_policies=3 \
    --config.edit_action_scales="(0.05, 0.05, 0.05)" \
    --config.selection_mode=own_reuse \
    --project_name=expo2_ocbench \
    --wandb_entity="${WANDB_ENTITY:-}"
