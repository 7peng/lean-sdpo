# Lean SDPO - Training an RL Agent on Lean 4 Theorem Proving

Fork of [SDPO](https://github.com/lasgroup/SDPO) (Self-Distilled Policy Optimization) adapted for Lean 4 formal theorem proving. Single commit (`ee0dfd8`) on top of upstream SDPO.

## Architecture Overview

**Pipeline**: Model generates Lean 4 proofs -> Lean compiler verifies -> binary reward (1.0/0.0) + error feedback -> SDPO self-distillation loop

**Key components**:
- **verl** (forked): Distributed RL training framework (Ray + FSDP + vLLM)
- **SDPO**: Self-distillation on top of PPO/GRPO - teacher model (EMA) provides demonstrations to the student
- **Lean 4.29.1**: Local installation used as the reward function (compiler-as-verifier)
- **Goedel-Prover-V2-8B**: Base model (Qwen2-based, 8B params, fine-tuned for Lean)

## Project Structure

```
/lfs/skampere1/0/eshaanb/lean-sdpo/
├── train.sh                          # Main entry point (activates envs, runs training)
├── training/
│   ├── train_lean_sdpo.sh            # Lightweight training launcher
│   └── test_lean_sdpo.sh             # Smoke test (1 epoch, small batches)
├── verl/                             # Forked verl framework (modified files noted below)
│   ├── trainer/
│   │   ├── main_ppo.py               # Entry point (MODIFIED: prctl hack for ptrace)
│   │   ├── config/
│   │   │   ├── ppo_trainer.yaml      # Base PPO config (defaults)
│   │   │   ├── sdpo.yaml             # SDPO overrides (loss_mode, rollout_correction)
│   │   │   ├── lean_sdpo.yaml        # Lean-specific config (model, LoRA, data paths)
│   │   │   ├── user.yaml             # Paths, checkpoint dirs, env vars ($TASK, $EXPERIMENT)
│   │   │   ├── engine/fsdp.yaml      # MODIFIED: model_dtype fp32->bfloat16
│   │   │   └── rollout/rollout.yaml  # MODIFIED: TP=1, multi_turn enabled, sleep_mode off
│   │   └── ppo/
│   │       └── ray_trainer.py        # RayPPOTrainer (orchestrates everything)
│   ├── utils/reward_score/
│   │   ├── __init__.py               # MODIFIED: dispatches lean/sorrydb/lean_workbook
│   │   └── lean.py                   # NEW: Lean proof verification reward function
│   ├── workers/
│   │   ├── fsdp_workers.py           # MODIFIED: debug print for model path
│   │   ├── config/rollout.py         # MODIFIED: enable_sleep_mode=False
│   │   └── rollout/sglang_rollout/   # MODIFIED: pidfd_getfd fix (file_system sharing)
│   └── ...
├── data/
│   ├── format/
│   │   ├── leandojo.py               # LeanDojo loader (tasksource/leandojo)
│   │   ├── lean_workbook.py          # Lean-Workbook loader (internlm/Lean-Workbook)
│   │   └── sorrydb.py                # SorryDB loader (open sorry statements)
│   ├── load_dataset.py               # Unified dataset loading CLI
│   ├── preprocess.py                 # JSON -> Parquet conversion
│   └── split_tasks.py                # Train/test splitting
├── datasets/
│   ├── leandojo/                     # ~41k examples (train.parquet + test.parquet)
│   ├── lean_workbook/                # ~27k examples (train.parquet + test.parquet)
│   └── sorrydb/                      # ~16.5k examples (train.parquet + test.parquet)
├── lean_env/
│   ├── lean-4.29.1-linux/            # Local Lean 4 installation
│   ├── activate_lean.sh              # Sets LEAN_PATH and PATH
│   └── proof_verify/                 # Persistent Lake project with Mathlib dependency
│       ├── lakefile.lean             # Requires mathlib4 @ v4.29.1
│       ├── lean-toolchain            # leanprover/lean4:v4.29.1
│       ├── ProofVerify.lean          # Overwritten per proof verification
│       └── .lake/                    # Pre-built Mathlib (huge, do not delete)
├── models/goedel_prover/
│   └── Goedel-Prover-V2-8B/         # 4x safetensors shards (~16GB total)
├── .venv/                            # Python 3.12 virtualenv
├── checkpoints/                      # Training checkpoints
├── outputs/                          # Hydra output dirs (per-run configs)
└── experiments/                      # Experiment configs (generalization, rich_feedback, ttt)
```

## Hydra Config Hierarchy

Configs compose via Hydra defaults (later overrides earlier):

```
ppo_trainer.yaml          # Base: algorithm, trainer, Ray, profiler defaults
  └── sdpo.yaml           # SDPO: loss_mode=sdpo, grpo, rollout_correction, n=8
      └── lean_sdpo.yaml  # Lean: model path, LoRA, data paths, self_distillation details
          └── user.yaml   # Paths: checkpoint dir, data dir, env var interpolation ($TASK, $EXPERIMENT)
```

**user.yaml requires env vars**: `$TASK` and `$EXPERIMENT` must be set before running. `train.sh` sets these automatically. The `TASK` env var controls the checkpoint subdirectory path.

## Datasets

Three Lean datasets are prepared, each in `datasets/<name>/` with `train.json`, `test.json`, `train.parquet`, `test.parquet`:

| Dataset | Source | Train | Test | Description |
|---------|--------|-------|------|-------------|
| leandojo | tasksource/leandojo | ~41k | ~500 | Mathlib theorems with traced tactics |
| lean_workbook | internlm/Lean-Workbook | ~27k | ~3k | Workbook problems with formal statements |
| sorrydb | SorryDB JSON | ~16.5k | ~1.8k | Open "sorry" statements (no ground truth proofs) |

**Current default dataset**: `train.sh` hardcodes `TASK=datasets/lean_workbook` and validates against `datasets/lean_workbook/train.parquet`. The `lean_sdpo.yaml` config also hardcodes `datasets/lean_workbook` paths.

**Parquet format** (required by verl): Each row has `data_source`, `prompt` (chat messages), `ability`, `reward_model` (dict with `style` and `ground_truth`), `extra_info` (dict with metadata including `problem` field used by reward function).

### Dataset Preparation

```bash
# 1. Load from HuggingFace and format
python data/load_dataset.py --dataset_name tasksource/leandojo --output_path datasets/leandojo/leandojo.json

# 2. Split train/test
python data/split_tasks.py --json_path datasets/leandojo/leandojo.json --output_dir datasets/leandojo --test_ratio 0.012 --seed 42

# 3. Convert to parquet
python data/preprocess.py --data_source datasets/leandojo
```

For lean_workbook and sorrydb, dedicated loaders exist in `data/format/` and `data/load_lean_workbook.py`, `data/load_sorrydb.py`.

## Reward Function (verl/utils/reward_score/lean.py)

Proof verification uses a **persistent Lake project** at `lean_env/proof_verify/` with Mathlib as a dependency. The flow:

1. Write proof to `ProofVerify.lean` (overwrites previous)
2. Remove cached `.olean` to force recompilation
3. Run `lake build` with timeout
4. Parse exit code: 0 = success (score 1.0), nonzero = failure (score 0.0)
5. Extract error message as feedback for SDPO reprompting

**File locking**: Uses `fcntl.flock` for exclusive access. This means **proof verification is serialized** - only one proof can be verified at a time across all workers. This is a major throughput bottleneck.

**Two combination strategies** based on `data_source`:
- `_combine_lean_workbook()`: Replaces `by sorry` / `sorry` suffix in formal statement with model proof
- `_combine_leandojo()`: Wraps goal state in `example` declaration (parses hypotheses and goal from `⊢` notation)

**Dispatch** in `__init__.py`: Routes `tasksource/leandojo`, `sorrydb`, `internlm/Lean-Workbook` to `lean.compute_score_with_feedback()`. Uses `extra_info` to get `formal_statement`, `problem`, or `goal_state`.

## SDPO Self-Distillation Settings (lean_sdpo.yaml)

```yaml
self_distillation:
  full_logit_distillation: true   # KL on full logit distributions
  alpha: 1.0                      # Reverse KL (mode-seeking)
  success_reward_threshold: 1.0   # Only use score=1.0 as demonstrations
  teacher_regularization: ema     # EMA teacher update
  teacher_update_rate: 0.05       # 5% per step
  distillation_topk: 20           # Top-k logits for efficiency
  max_reprompt_len: 10240
  include_environment_feedback: true  # Feed Lean errors back
  environment_feedback_only_without_solution: true
  dont_reprompt_on_self_success: true
```

**Reprompting template**: On failure, the model sees the original prompt + a successful previous attempt + Lean error feedback, enabling learning from both successes and failures.

## Source Code Modifications (vs upstream SDPO)

All changes are in a single commit. Key modifications to verl:

1. **`main_ppo.py`**: Added `prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY)` hack at module level to allow ptrace between processes. This is needed in restricted environments.

2. **`engine/fsdp.yaml`**: Changed `model_dtype: fp32` -> `bfloat16` (halves FSDP memory).

3. **`rollout/rollout.yaml`**: Changed `tensor_model_parallel_size: 2` -> `1`, `max_model_len: null` -> `16384`, enabled `multi_turn` with `max_user_turns: 3`, `max_parallel_calls: 32`. Set `gpu_memory_utilization: 0.5` -> `0.6`.

4. **`rollout.py`**: Changed `enable_sleep_mode: bool = True` -> `False`.

5. **SGLang rollout files** (3 files): Added `TORCH_MULTIPROCESSING_SHARING_STRATEGY=file_system` env var before torch import, disabled `enable_memory_saver`, wrapped `launch_server` with env var fix. All to fix `pidfd_getfd: Operation not permitted` errors.

6. **`reward_score/__init__.py`**: Added lean/sorrydb/lean_workbook dispatch block.

7. **`reward_score/lean.py`**: New file - entire Lean proof verification system.

## Running Training

### Quick Start
```bash
# Set GPUs and run (train.sh handles all env activation)
CUDA_VISIBLE_DEVICES=0,1 bash train.sh [experiment_name] [config_name] [dataset] [additional_hydra_overrides...]

# Examples:
bash train.sh                                    # defaults: lean_workbook dataset, auto experiment name
bash train.sh my-run lean_sdpo sorrydb           # train on sorrydb
bash train.sh my-run lean_sdpo lean_workbook actor_rollout_ref.actor.optim.lr=5e-7
```

`train.sh` does:
1. Activates `.venv` and Lean env
2. Detects GPU count from `CUDA_VISIBLE_DEVICES` (defaults to `0,1`)
3. Sets TP=1, DP=NUM_GPUS, computes batch sizes
4. Sets `TASK=datasets/<dataset>`, `EXPERIMENT` from arg or timestamp
5. Validates model/data paths exist
6. Runs `python -m verl.trainer.main_ppo --config-name lean_sdpo` with Hydra overrides

### Manual Training
```bash
source .venv/bin/activate
source lean_env/activate_lean.sh
export PYTHONPATH=/lfs/skampere1/0/eshaanb/lean-sdpo:$PYTHONPATH
export TASK=datasets/lean_workbook
export EXPERIMENT=my-experiment

python -m verl.trainer.main_ppo \
    --config-name lean_sdpo \
    actor_rollout_ref.model.path=models/goedel_prover/Goedel-Prover-V2-8B \
    data.train_files=datasets/lean_workbook/train.parquet \
    data.val_files=datasets/lean_workbook/test.parquet \
    trainer.n_gpus_per_node=2
```

### Cleanup After Training
```bash
pkill -f main_ppo    # Stop training
pkill -9 -f ray      # Kill Ray cluster
```

## Resolved Issues

All 16 originally identified flaws have been fixed:

1. **Reward parallelism** - Rewrote `lean.py` to use temp files + `ProcessPoolExecutor` (8-20x speedup, ~320s -> ~40s)
2. **`_combine_leandojo` fragility** - Fixed to handle multi-goal states (takes first goal), case splits (`| `), and parenthesizes each hypothesis individually
3. **OOM crashes** - Root cause was TP=2 (now fixed to TP=1, DP=NUM_GPUS); FSDP dtype already changed to bfloat16
4. **Score always 1.0** - Root cause was `sorry` returning exit code 0; now detected via output text and rejected
5. **Config path inconsistency** - `user.yaml` now uses `${vars.task}` (from `$TASK` env var); `lean_sdpo.yaml` no longer hardcodes data paths
6. **ProofVerify.lean garbage** - Cleaned to minimal placeholder
7. **train.sh 3rd arg** - Now accepts `[experiment_name] [config_name] [dataset] [additional_args...]`
8. **user.yaml stale defaults** - Fixed model path to local, sequence lengths to 4096, data paths use `$TASK`
9. **WandB disabled** - Re-enabled: `logger: [console, wandb]`
10. **Multi-turn enabled** - Disabled in `rollout.yaml`
11. **TP/DP mismatch** - `train.sh` now sets `DP_SIZE=$NUM_GPUS`, TP=1 consistently
12. **Hardcoded activate_lean.sh** - Now uses `$(dirname "${BASH_SOURCE[0]}")` for portability
13. **elan binaries in git** - Added `elan-init`, `elan.tar.gz` to `.gitignore`
14. **Vim swap file** - Deleted `.cat.swp`, added `*.swp` pattern already in `.gitignore`
15. **Contradictory comment** - Removed misleading comment from `use_torch_compile`
16. **Inconsistent data formats** - `leandojo.py` now outputs same schema as `lean_workbook.py` (`kind`, `dataset`, etc.)

## Key Configuration Parameters

| Parameter | Location | Default | Notes |
|-----------|----------|---------|-------|
| `actor.policy_loss.loss_mode` | sdpo.yaml | `sdpo` | Core SDPO toggle |
| `algorithm.adv_estimator` | sdpo.yaml | `grpo` | No critic needed |
| `actor.self_distillation.alpha` | lean_sdpo.yaml | `1.0` | Reverse KL |
| `actor.self_distillation.teacher_update_rate` | lean_sdpo.yaml | `0.05` | EMA rate |
| `model.lora.rank` | lean_sdpo.yaml | `64` | LoRA rank |
| `model.lora.alpha` | lean_sdpo.yaml | `16` | LoRA scaling |
| `rollout.n` | lean_sdpo.yaml | `4` | Rollouts per prompt |
| `rollout.gpu_memory_utilization` | lean_sdpo.yaml | `0.4` | vLLM KV cache fraction |
| `data.max_prompt_length` | lean_sdpo.yaml | `4096` | Max input tokens |
| `data.max_response_length` | lean_sdpo.yaml | `4096` | Max output tokens |
| `data.train_batch_size` | lean_sdpo.yaml | `64` | Overridden by train.sh |
| `trainer.total_epochs` | lean_sdpo.yaml | `100` | Training epochs |
| `trainer.save_epochs` | lean_sdpo.yaml | `10` | Checkpoint frequency |
| `trainer.n_gpus_per_node` | user.yaml | `2` | Overridden by train.sh |

## References

- [SDPO Paper](https://arxiv.org/abs/2601.20802) - Self-Distilled Policy Optimization
- [SDPO GitHub](https://github.com/lasgroup/SDPO) - Upstream repository
- [verl](https://github.com/volcengine/verl) - Base RL training framework
- [LeanDojo](https://leandojo.org/) - Lean 4 theorem proving benchmark
- [Goedel-LM](https://huggingface.co/Goedel-LM) - Base model family
