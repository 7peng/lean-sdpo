# Lean SDPO Setup Documentation

This document describes the setup for training language models on Lean 4 theorem proving using Self-Distilled Policy Optimization (SDPO).

## Project Overview

- **Project**: lean-sdpo (SDPO for Lean 4 theorem proving)
- **Base Framework**: [SDPO](https://github.com/lasgroup/SDPO) - Reinforcement Learning via Self-Distillation
- **Goal**: Train language models to generate formal proofs in Lean 4
- **Model**: Goedel-LM/Goedel-Prover-V2-8B
- **Dataset**: tasksource/leandojo (LeanDojo Benchmark 4)

## Project Structure

```
/lfs/skampere1/0/eshaanb/lean-sdpo/
├── data/
│   ├── format/
│   │   ├── leandojo.py          # LeanDojo dataset loader
│   │   ├── code.py              # Code dataset loader
│   │   ├── math.py              # Math dataset loader
│   │   └── ...
│   ├── load_dataset.py          # Dataset loading script
│   ├── split_tasks.py           # Train/test split script
│   ├── preprocess.py            # Parquet preprocessing script
│   └── README.md                # Data documentation
├── datasets/
│   └── leandojo/
│       ├── leandojo.json        # Raw dataset
│       ├── train.json           # Training split (41,443 samples)
│       ├── test.json            # Validation split (501 samples)
│       ├── train.parquet        # Preprocessed train data
│       └── test.parquet         # Preprocessed test data
├── lean_env/
│   ├── lean-4.29.1-linux/       # Local Lean 4 installation
│   ├── activate_lean.sh         # Lean environment activation script
│   └── minif2f_test/            # Sample Lean project
├── models/
│   └── goedel_prover/
│       └── Goedel-Prover-V2-8B/ # Downloaded model (16GB)
├── verl/
│   └── trainer/
│       └── config/              # Training configuration files
└── experiments/
    ├── generalization/          # Generalization experiments
    └── rich_feedback/           # Rich feedback experiments
```

## Setup Steps

### 1. Lean Environment Setup

Lean 4 is installed locally in `lean_env/lean-4.29.1-linux/` without requiring global installation.

**Activation:**
```bash
source lean_env/activate_lean.sh
```

**Verify installation:**
```bash
source lean_env/activate_lean.sh
lean --version    # Should show: Lean (version 4.29.1, ...)
lake --version    # Should show: Lake version 5.0.0-src+...
```

**Manual Lean Installation (if needed):**
```bash
# Download Lean 4.29.1
curl -sL "https://github.com/leanprover/lean4/releases/download/v4.29.1/lean-4.29.1-linux.tar.zst" -o lean.tar.zst
zstd -d lean.tar.zst -o lean.tar
tar -xf lean.tar

# Set environment variables
export LEAN_PATH=/path/to/lean-4.29.1-linux
export PATH="$LEAN_PATH/bin:$PATH"
```

### 2. Model Setup

**Goedel Prover V2 8B:**
```bash
# Create directory
mkdir -p models/goedel_prover

# Download model
huggingface-cli download Goedel-LM/Goedel-Prover-V2-8B \
    --local-dir models/goedel_prover/Goedel-Prover-V2-8B
```

**Model Location:** `models/goedel_prover/Goedel-Prover-V2-8B/` (16GB)

**Sources:**
- [Goedel-LM/Goedel-Prover-V2-8B](https://huggingface.co/Goedel-LM/Goedel-Prover-V2-8B)
- [tasksource/leandojo](https://huggingface.co/datasets/tasksource/leandojo)

### 3. Dataset Preparation

The dataset is already prepared and located in `datasets/leandojo/`.

**To reproduce dataset preparation:**

```bash
# 1. Load dataset
.venv/bin/python data/load_dataset.py \
    --dataset_name tasksource/leandojo \
    --output_path datasets/leandojo/leandojo.json

# 2. Split into train/validation (500 val samples)
.venv/bin/python data/split_tasks.py \
    --json_path datasets/leandojo/leandojo.json \
    --output_dir datasets/leandojo \
    --test_ratio 0.011920656112912455 \
    --seed 42

# 3. Preprocess to parquet
.venv/bin/python data/preprocess.py --data_source datasets/leandojo
```

**Dataset Statistics:**
- Train: 41,443 examples
- Validation: 501 examples
- Total: 41,944 examples

**Dataset Format:**
- Pure Lean proofs (no natural language)
- Each example contains:
  - Initial theorem state (context)
  - Complete proof as sequence of Lean tactics
  - Metadata (theorem name, file path, etc.)

**Sample Entry:**
```python
{
    "data_source": "tasksource/leandojo",
    "ability": "lean",
    "prompt": "Prove the following theorem in Lean 4.\n\n[theorem state]",
    "reward_model": {
        "style": "lean",
        "ground_truth": "by\nrw [(commute_X_pow p n).eq, coeff_mul_X_pow]"
    }
}
```

## Training Configuration

### Key Configuration Files

- `verl/trainer/config/sdpo.yaml` - SDPO-specific settings
- `verl/trainer/config/ppo_trainer.yaml` - Base PPO trainer config
- `verl/trainer/config/user.yaml` - User-specific paths

### Important SDPO Settings

Located at `actor.self_distillation`:

- `loss_mode`: "sdpo" - Enable self-distillation
- `alpha`: 0.0-1.0 - KL interpolation (0=forward KL, 1=reverse KL, 0.5=JSD)
- `success_reward_threshold`: 1.0 - Minimum reward for successful demonstrations
- `teacher_update_rate`: 0.01-0.1 - EMA update rate for teacher
- `max_reprompt_len`: 10240 - Max token length for reprompted prompts

### LoRA Configuration

Located at `actor_rollout_ref.actor.lora`:

```yaml
lora:
  type: lora
  rank: 64  # Set to positive value to enable LoRA
  alpha: 16
  target_modules: all-linear
  lora_A_init_method: xavier
  lora_B_init_method: zero
```

## Running Training

### Quick Start (Recommended)

Use the `train.sh` script for a complete training setup with all environments activated:

```bash
# Full training run with default settings
bash train.sh

# Or with custom experiment name
bash train.sh my-lean-experiment

# Or with additional arguments
bash train.sh my-experiment lean_sdpo datasets/leandojo actor_rollout_ref.actor.optim.lr=5e-7
```

### Training Scripts

Three training scripts are provided in `training/`:

1. **`train.sh`** (project root) - Main entry point, activates all environments
2. **`training/train_lean_sdpo.sh`** - SDPO training script with environment setup
3. **`training/test_lean_sdpo.sh`** - Test script for verification (minimal iterations)

#### train.sh

Located at project root, this script:
- Activates the Python virtual environment (`.venv/`)
- Activates the Lean environment (`lean_env/`)
- Sets all required environment variables
- Runs the SDPO training with proper configuration

**Usage:**
```bash
bash train.sh [experiment_name] [config_name] [data_path] [additional_args...]
```

**Example:**
```bash
# Basic usage
bash train.sh

# With custom experiment name
bash train.sh lean-sdpo-run-1

# With custom config and arguments
bash train.sh my-experiment lean_sdpo datasets/leandojo trainer.total_epochs=50
```

#### training/train_lean_sdpo.sh

SDPO training script with full environment configuration:

```bash
bash training/train_lean_sdpo.sh <experiment_name> <config_name> <data_path> [args...]
```

**Features:**
- Sets Lean environment variables
- Configures WandB logging
- Validates file paths before training
- Passes additional arguments to the training command

#### training/test_lean_sdpo.sh

Test script for setup verification:

```bash
bash training/test_lean_sdpo.sh
```

**Features:**
- Verifies Lean installation
- Verifies model files
- Verifies training data
- Runs minimal iterations (1 epoch, small batch size)
- Use this to confirm setup before full training

### Training Configuration Files

#### verl/trainer/config/lean_sdpo.yaml

Custom configuration for Lean SDPO training:

**Key Settings:**
- **Model Path**: Points to Goedel-Prover-V2-8B
- **LoRA**: rank=64, alpha=16, all-linear modules
- **SDPO**: self-distillation with alpha=1.0 (reverse KL)
- **Data**: train.parquet, test.parquet from LeanDojo
- **Environment**: Lean path and timeout configuration

**Override settings via command line:**
```bash
bash train.sh my-exp lean_sdpo datasets/leandojo \
    actor_rollout_ref.actor.lora.rank=128 \
    actor_rollout_ref.actor.optim.lr=5e-7 \
    trainer.total_epochs=50
```

### Basic Training Command (Manual)

If you prefer manual setup:

```bash
# Activate environments
source .venv/bin/activate
source lean_env/activate_lean.sh

# Set environment variables
export WANDB_ENTITY="your-team"
export PYTHONPATH=/lfs/skampere1/0/eshaanb/lean-sdpo:$PYTHONPATH

# Run training
python -m verl.trainer.main_ppo \
    --config-name lean_sdpo \
    actor_rollout_ref.model.path=models/goedel_prover/Goedel-Prover-V2-8B \
    data.train_files=datasets/leandojo/train.parquet \
    data.val_files=datasets/leandojo/test.parquet
```

### Monitoring Training

**Ray Dashboard:**
Training starts a Ray dashboard at `http://127.0.0.1:8265` for monitoring.

**WandB Logging:**
- Entity: `lean-sdpo` (configurable via `WANDB_ENTITY`)
- Project: `goedel-prover-lean-theorem-proving`
- Run name: Auto-generated from experiment name

**Checkpoints:**
- Saved to: `checkpoints/datasets/leandojo/<experiment_name>/`
- Frequency: Every 5 epochs (configurable via `trainer.save_freq`)
- Max checkpoints to keep: 2 (configurable via `trainer.max_actor_ckpt_to_keep`)

### Stopping Training

To stop training gracefully:
```bash
# Press Ctrl+C in the terminal
# Training will complete current iteration and save checkpoint
```

To force stop immediately:
```bash
# Press Ctrl+C twice
# Or kill from another terminal
pkill -f main_ppo
```

Clean up Ray processes:
```bash
pkill -9 -f ray
```

## Training Script Details

### Script File Descriptions

| Script | Location | Purpose |
|--------|----------|---------|
| `train.sh` | Project root | Main entry point, activates all environments |
| `train_lean_sdpo.sh` | `training/` | SDPO training with Lean environment setup |
| `test_lean_sdpo.sh` | `training/` | Test script for setup verification |

### Environment Activation

**train.sh** activates:
1. **Python Virtual Environment** (`.venv/bin/activate`)
   - Contains all Python dependencies
   - Includes verl, torch, transformers, vllm, flash-attn

2. **Lean Environment** (`lean_env/activate_lean.sh`)
   - Sets `LEAN_PATH` to local Lean 4.29.1 installation
   - Adds Lean binaries to PATH
   - Required for reward function (proof verification)

3. **Environment Variables**
   - `PYTHONPATH`: Includes project root for imports
   - `WANDB_ENTITY`: Team name for logging
   - `WANDB_PROJECT`: Project name for logging
   - `VLLM_USE_V1=1`: Enable vLLM v1
   - `PYTHONBUFFERED=1`: Unbuffer Python output

### Reward Function Integration

The Lean reward function (`verl/utils/reward_score/lean.py`) is integrated with SDPO:

- **Input**: Generated proof (model output) + theorem state (from dataset)
- **Process**: Creates temporary Lean file, runs `lake build`
- **Output**: Score (1.0 for correct, 0.0 for incorrect) + error feedback
- **Feedback**: Lean error messages are used for self-distillation

**Rich Feedback Flow:**
1. Model generates proof
2. Lean environment verifies proof
3. If incorrect, error message is captured
4. Error message is fed back to model via reprompting
5. Model learns from both successes and failures

## Environment Feedback

The SDPO framework supports rich environment feedback (e.g., Lean error messages):

- `actor.self_distillation.include_environment_feedback`: True
- `actor.self_distillation.reprompt_template`: Template for reprompting with feedback

Feedback is automatically extracted from the environment response and used for self-distillation.

## Reward Functions

Located at `verl/utils/reward_score/`:

- `default_compute_score()` - Main reward function dispatcher
- Add custom reward functions for new data sources
- For Lean: Add to `__init__.py` with data_source check

## Python Environment

**Virtual Environment:** `.venv/` (already created)

**Key Dependencies:**
- torch>=2.5.1
- verl (SDPO framework)
- transformers
- vllm (for inference)
- flash-attn
- datasets

**Install dependencies:**
```bash
pip install -r requirements.txt
pip install -e .
```

## Troubleshooting

### Lean Not Found
```bash
source lean_env/activate_lean.sh
```

### Model Not Found
```bash
export MODEL_PATH=/lfs/skampere1/0/eshaanb/lean-sdpo/models/goedel_prover/Goedel-Prover-V2-8B
```

### CUDA Issues
```bash
# Check CUDA version
nvidia-smi

# Ensure PyTorch CUDA compatibility
python -c "import torch; print(torch.cuda.is_available())"
```

## References

- [SDPO Paper](https://arxiv.org/abs/2601.20802)
- [SDPO GitHub](https://github.com/lasgroup/SDPO)
- [LeanDojo](https://leandojo.org/)
- [Goedel-LM](https://huggingface.co/Goedel-LM)
