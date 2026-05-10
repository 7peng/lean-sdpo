#!/bin/bash
# Training script for Lean SDPO with Goedel Prover V2 8B

# Unset environment variables that might interfere
unset VLLM_ATTENTION_BACKEND
export VLLM_USE_V1=1
export PYTHONBUFFERED=1

# SGLang memory stability fixes
export SGL_DISABLE_TP_MEMORY_INBALANCE_CHECK=True
# Disable torch_memory_saver (causes CUDA out of memory errors)
export SGL_TORCH_MEMORY_SAVER_ENABLED=0

# Disable core dumps
ulimit -c 0

# Lean environment setup
export LEAN_PATH=/lfs/skampere1/0/eshaanb/lean-sdpo/lean_env/lean-4.29.1-linux
export PATH="$LEAN_PATH/bin:$PATH"

# Python environment
export PYTHONPATH=/lfs/skampere1/0/eshaanb/lean-sdpo:$PYTHONPATH

# WandB configuration
export WANDB_ENTITY="lean-sdpo"
export WANDB_PROJECT="goedel-prover-lean-theorem-proving"

# Experiment configuration
export EXPERIMENT=${1:-"lean-sdpo-test"}
CONFIG_NAME=${2:-"lean_sdpo"}
TASK=${3:-"datasets/leandojo"}

# Remove first three arguments from command line
if [ "$#" -ge 3 ]; then
    shift 3
else
    echo "Usage: $0 <experiment_name> <config_name> <data_path> [additional_args...]"
    echo "Example: $0 lean-test lean_sdpo datasets/leandojo actor_rollout_ref.actor.optim.lr=1e-6"
    exit 1
fi

echo "======================================================================"
echo "Lean SDPO Training Configuration"
echo "======================================================================"
echo "Experiment: $EXPERIMENT"
echo "Config: $CONFIG_NAME"
echo "Task: $TASK"
echo "Lean Path: $LEAN_PATH"
echo "Model Path: /lfs/skampere1/0/eshaanb/lean-sdpo/models/goedel_prover/Goedel-Prover-V2-8B"
echo "Arguments: $@"
echo "======================================================================"
echo ""

# Run training
python -m verl.trainer.main_ppo \
    --config-name $CONFIG_NAME \
    "$@"
