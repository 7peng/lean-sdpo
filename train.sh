#!/bin/bash
# Main training script for Lean SDPO
# This script activates all required environments and runs SDPO training
#
# Usage: CUDA_VISIBLE_DEVICES=0,1,2,3 bash train.sh [experiment_name] [config_name] [dataset] [additional_args...]
#
# Arguments:
#   experiment_name  - Name for this run (default: lean-sdpo-<timestamp>)
#   config_name      - Hydra config name (default: lean_sdpo)
#   dataset          - Dataset path under datasets/ (default: lean_workbook)
#   additional_args  - Extra Hydra overrides
#
# The script automatically detects the number of GPUs from CUDA_VISIBLE_DEVICES
# and adjusts batch sizes and parallelism settings accordingly.

set -e  # Exit on error

# =============================================================================
# ENVIRONMENT ACTIVATION
# =============================================================================

# Get the project root directory
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

echo "======================================================================"
echo "Lean SDPO Training"
echo "======================================================================"
echo "Project Root: $PROJECT_ROOT"
echo ""

# 1. Activate Python Virtual Environment
# Always use the project's .venv directory
if [ -d "$PROJECT_ROOT/.venv" ]; then
    echo "[1/4] Activating Python virtual environment..."
    source "$PROJECT_ROOT/.venv/bin/activate"
    echo "  ✓ Python environment activated: $(which python)"
else
    echo "  ✗ Error: Virtual environment not found at $PROJECT_ROOT/.venv"
    exit 1
fi

# 2. Activate Lean Environment
if [ -d "lean_env/lean-4.29.1-linux" ]; then
    echo "[2/4] Activating Lean environment..."
    source lean_env/activate_lean.sh
    echo "  ✓ Lean environment activated: $(which lean)"
else
    echo "  ✗ Error: Lean installation not found at lean_env/lean-4.29.1-linux/"
    exit 1
fi

# 3. Set Python Path
echo "[3/4] Setting Python path..."
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"
echo "  ✓ PYTHONPATH updated"

# =============================================================================
# GPU DETECTION AND CONFIGURATION
# =============================================================================

echo "[4/4] Detecting GPU configuration..."

# Detect number of GPUs from CUDA_VISIBLE_DEVICES
if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    echo "  ⚠ Warning: CUDA_VISIBLE_DEVICES not set"
    echo "  Using default: GPUs 0,1"
    export CUDA_VISIBLE_DEVICES="0,1"
fi

# Count GPUs from CUDA_VISIBLE_DEVICES
IFS=',' read -ra GPU_ARRAY <<< "$CUDA_VISIBLE_DEVICES"
NUM_GPUS="${#GPU_ARRAY[@]}"

echo "  ✓ CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "  ✓ Detected GPUs: $NUM_GPUS"

# Calculate optimal settings based on GPU count
# TP=1 is correct for 8B model (fits on one GPU). DP scales with GPU count.
TP_SIZE=1
#DP_SIZE=$NUM_GPUS
DP_SIZE=1 # VERL automatically handles this for us.

# Batch sizes: must be >= ppo_mini_batch_size (16 in lean_sdpo.yaml)
TRAIN_BATCH_SIZE=$((NUM_GPUS * 32))
VAL_BATCH_SIZE=$((NUM_GPUS * 8))

echo "  ✓ Tensor Parallel Size: $TP_SIZE"
echo "  ✓ Data Parallel Size: $DP_SIZE"
echo "  ✓ Train Batch Size: $TRAIN_BATCH_SIZE"
echo "  ✓ Val Batch Size: $VAL_BATCH_SIZE"

# =============================================================================
# ENVIRONMENT VARIABLES
# =============================================================================

# Set USER environment variable (required by some configs)
export USER="${USER:-$(whoami)}"

# Lean environment (already set by activate_lean.sh)
# LEAN_PATH and PATH are configured

# WandB configuration
export WANDB_ENTITY="${WANDB_ENTITY:-lean-sdpo}"
export WANDB_PROJECT="${WANDB_PROJECT:-goedel-prover-lean-theorem-proving}"

# Experiment configuration
# IMPORTANT: Set TASK and EXPERIMENT early as they're needed by user.yaml config
export EXPERIMENT="${1:-lean-sdpo-$(date +%Y%m%d-%H%M%S)}"
CONFIG_NAME="${2:-lean_sdpo}"
DATASET_NAME="${3:-lean_workbook}"
export TASK="datasets/${DATASET_NAME}"

# Model path (local installation)
export MODEL_PATH="${MODEL_PATH:-$PROJECT_ROOT/models/goedel_prover/Goedel-Prover-V2-8B}"

# Ray configuration
unset RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES

# Distributed configuration for vLLM
export NCCL_TIMEOUT=7200  # 2 hours timeout for NCCL operations
export VLLM_WORKER_MULTIPROC_METHOD=spawn  # Required for vLLM multiprocessing
export TORCH_DIST_TIMEOUT=7200  # 2 hours timeout for torch distributed

# Store additional args (after the first 3) in a separate variable
ADDITIONAL_ARGS=()
if [ $# -ge 4 ]; then
    shift 3
    ADDITIONAL_ARGS=("$@")
fi

# =============================================================================
# VALIDATION
# =============================================================================

echo ""
echo "Validating setup..."

# Check Lean installation
if ! command -v lean &> /dev/null; then
    echo "  ✗ Error: 'lean' command not found"
    exit 1
fi
echo "  ✓ Lean found: $(lean --version | head -1)"

# Check model
if [ ! -d "$MODEL_PATH" ]; then
    echo "  ✗ Error: Model not found at $MODEL_PATH"
    exit 1
fi
echo "  ✓ Model found: $MODEL_PATH"

# Check training data
TRAIN_DATA="$PROJECT_ROOT/$TASK/train.parquet"
VAL_DATA="$PROJECT_ROOT/$TASK/test.parquet"

if [ ! -f "$TRAIN_DATA" ]; then
    echo "  ✗ Error: Training data not found at $TRAIN_DATA"
    exit 1
fi
echo "  ✓ Training data found: $TRAIN_DATA"

if [ ! -f "$VAL_DATA" ]; then
    echo "  ✗ Error: Validation data not found at $VAL_DATA"
    exit 1
fi
echo "  ✓ Validation data found: $VAL_DATA"

echo ""
echo "======================================================================"
echo "Training Configuration"
echo "======================================================================"
echo "Experiment Name: $EXPERIMENT"
echo "Config: $CONFIG_NAME"
echo "Data: $TASK"
echo "Model: $MODEL_PATH"
echo "Train Data: $TRAIN_DATA"
echo "Val Data: $VAL_DATA"
echo "GPUs: $NUM_GPUS ($CUDA_VISIBLE_DEVICES)"
echo "Tensor Parallel: $TP_SIZE"
echo "Data Parallel: $DP_SIZE"
echo "Train Batch Size: $TRAIN_BATCH_SIZE"
echo "Val Batch Size: $VAL_BATCH_SIZE"
echo "WandB Entity: $WANDB_ENTITY"
echo "WandB Project: $WANDB_PROJECT"
echo ""
echo "Additional Arguments: ${ADDITIONAL_ARGS[*]:-none}"
echo "======================================================================"
echo ""

# =============================================================================
# TRAINING
# =============================================================================

echo "Starting SDPO training..."
echo "Press Ctrl+C to stop training gracefully"
echo ""

# Build Hydra override arguments for GPU-specific settings
HYDRA_OVERRIDES=(
    "trainer.n_gpus_per_node=$NUM_GPUS"
    "data.train_batch_size=$TRAIN_BATCH_SIZE"
    "data.val_batch_size=$VAL_BATCH_SIZE"
    "actor_rollout_ref.rollout.tensor_model_parallel_size=$TP_SIZE"
    "actor_rollout_ref.rollout.data_parallel_size=$DP_SIZE"
    "+ray_kwargs.ray_init.num_gpus=$NUM_GPUS"
)

# Run training with automatic GPU configuration
# CUDA_VISIBLE_DEVICES is already set from the environment
python -m verl.trainer.main_ppo \
    --config-name "$CONFIG_NAME" \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    data.train_files="$TRAIN_DATA" \
    data.val_files="$VAL_DATA" \
    "${HYDRA_OVERRIDES[@]}" \
    "${ADDITIONAL_ARGS[@]}"

# =============================================================================
# CLEANUP
# =============================================================================

EXIT_CODE=$?

echo ""
echo "======================================================================"
echo "Training completed with exit code: $EXIT_CODE"
echo "======================================================================"

if [ $EXIT_CODE -eq 0 ]; then
    echo "Training completed successfully!"
    echo "Checkpoints saved to: $PROJECT_ROOT/checkpoints/$TASK/$EXPERIMENT/"
else
    echo "Training failed with exit code: $EXIT_CODE"
fi

exit $EXIT_CODE
