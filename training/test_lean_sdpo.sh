#!/bin/bash
# Test script for Lean SDPO - runs a few iterations to verify setup

echo "======================================================================"
echo "Lean SDPO Test Run - Goedel Prover V2 8B with LoRA"
echo "======================================================================"

# Unset environment variables that might interfere
unset VLLM_ATTENTION_BACKEND
export VLLM_USE_V1=1
export PYTHONBUFFERED=1

# Lean environment setup
export LEAN_PATH=/lfs/skampere1/0/eshaanb/lean-sdpo/lean_env/lean-4.29.1-linux
export PATH="$LEAN_PATH/bin:$PATH"

# Python environment
export PYTHONPATH=/lfs/skampere1/0/eshaanb/lean-sdpo:$PYTHONPATH

# WandB configuration
export WANDB_ENTITY="lean-sdpo"
export WANDB_PROJECT="goedel-prover-lean-test"

# Experiment configuration
export EXPERIMENT="lean-sdpo-test"
export TASK="datasets/leandojo"

# Model path (local)
MODEL_PATH="/lfs/skampere1/0/eshaanb/lean-sdpo/models/goedel_prover/Goedel-Prover-V2-8B"

echo ""
echo "Configuration:"
echo "  Lean Path: $LEAN_PATH"
echo "  Model Path: $MODEL_PATH"
echo "  Train Data: /lfs/skampere1/0/eshaanb/lean-sdpo/datasets/leandojo/train.parquet"
echo "  Val Data: /lfs/skampere1/0/eshaanb/lean-sdpo/datasets/leandojo/test.parquet"
echo ""

# Verify files exist
echo "Verifying setup..."
if [ ! -d "$LEAN_PATH" ]; then
    echo "ERROR: Lean installation not found at $LEAN_PATH"
    exit 1
fi
echo "  ✓ Lean installation found"

if [ ! -d "$MODEL_PATH" ]; then
    echo "ERROR: Model not found at $MODEL_PATH"
    exit 1
fi
echo "  ✓ Model found"

if [ ! -f "/lfs/skampere1/0/eshaanb/lean-sdpo/datasets/leandojo/train.parquet" ]; then
    echo "ERROR: Training data not found"
    exit 1
fi
echo "  ✓ Training data found"

echo ""
echo "Starting training test run (press Ctrl+C to stop)..."
echo "======================================================================"
echo ""

# Run training with minimal iterations for testing
python -m verl.trainer.main_ppo \
    --config-name lean_sdpo \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    trainer.total_epochs=1 \
    trainer.test_freq=1000 \
    trainer.save_freq=1000 \
    data.train_batch_size=4 \
    actor_rollout_ref.rollout.n=2 \
    actor_rollout_ref.actor.ppo_mini_batch_size=2 \
    actor_rollout_ref.actor.optim.lr=1e-6

echo ""
echo "======================================================================"
echo "Test run completed"
echo "======================================================================"
