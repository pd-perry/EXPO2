#!/usr/bin/env bash
set -e

# Run from the repository root. Choose a task and seed below.
# Tasks: lift, can, square, tool_hang.
TASK="square"
SEED=1
DATA_ROOT="./robomimic/datasets"  # Contains <task>/ph/low_dim_v141.hdf5.

case "$TASK" in
    lift)
        NUM_DATA=5
        ;;
    can)
        NUM_DATA=50
        ;;
    square)
        NUM_DATA=100
        ;;
    tool_hang)
        NUM_DATA=0
        ;;
    *)
        echo "Unsupported task: $TASK" >&2
        exit 1
        ;;
esac

# num_data=0 uses all demonstrations (200 for Tool Hang).
XLA_PYTHON_CLIENT_PREALLOCATE=false python train_robo.py \
    --env_name="$TASK" \
    --seed="$SEED" \
    --dataset_dir=ph \
    --dataset_path="$DATA_ROOT/$TASK/ph/low_dim_v141.hdf5" \
    --num_data="$NUM_DATA" \
    --chunk_size=1 \
    --per_step_updates=False \
    --bootstrap_on_truncation=False \
    --batch_size=256 \
    --utd_ratio=20 \
    --offline_ratio=0.5 \
    --pretrain_steps=0 \
    --start_training=5000 \
    --max_steps=300000 \
    --eval_interval=25000 \
    --eval_episodes=100 \
    --eval_workers=8 \
    --tqdm=False \
    --config=configs/expo2_config.py \
    --config.base_policy_type=ddpm \
    --config.hidden_dims="(256, 256, 256)" \
    --config.num_qs=10 \
    --config.num_min_qs=2 \
    --config.discount=0.99 \
    --config.actor_lr=3e-4 \
    --config.decay_steps=3000000 \
    --config.N=8 \
    --config.num_edit_policies=3 \
    --config.edit_action_scales="(0.05, 0.05, 0.05)" \
    --config.selection_mode=own_reuse \
    --project_name=expo2_robomimic \
    --wandb_entity="${WANDB_ENTITY:-}"
