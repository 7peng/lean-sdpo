# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Lean 4 Theorem Proving Reward Function for SDPO
#
# Verifies proofs by invoking `lean` directly on temp files with LEAN_PATH
# pointing to the pre-built Mathlib .olean files. Each verification runs
# in its own temp file, enabling full parallelism across a batch.

import subprocess
import os
import re
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, Any, List, Optional

# Path to the project root (4 levels up from this file)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

# Path to the Lean binary
_LEAN_BIN = os.path.join(_PROJECT_ROOT, "lean_env", "lean-4.29.1-linux", "bin", "lean")

# Pre-built library paths for LEAN_PATH (Mathlib + all transitive deps)
_LAKE_DIR = os.path.join(_PROJECT_ROOT, "lean_env", "proof_verify", ".lake")
_LEAN_PATH = ":".join([
    os.path.join(_LAKE_DIR, "packages", pkg, ".lake", "build", "lib", "lean")
    for pkg in ["mathlib", "aesop", "batteries", "Qq", "plausible",
                "proofwidgets", "LeanSearchClient", "importGraph"]
] + [os.path.join(_LAKE_DIR, "build", "lib", "lean")])

# Default parallelism: use up to 64 workers (bounded by OS)
_DEFAULT_MAX_WORKERS = int(os.environ.get("LEAN_VERIFY_WORKERS", "64"))


def _build_lean_env() -> dict:
    """Build environment variables for running lean."""
    env = os.environ.copy()
    env["LEAN_PATH"] = _LEAN_PATH
    lean_bin_dir = os.path.dirname(_LEAN_BIN)
    env["PATH"] = f"{lean_bin_dir}:{env.get('PATH', '')}"
    return env


def _combine_lean_workbook(formal_statement: str, proof: str) -> Optional[str]:
    """Combine a lean_workbook formal statement with a model-generated proof.

    The formal statement looks like:
        theorem foo (x : N) : x = x   :=  by sorry
    The model generates a proof like:
        by exact ...
    We replace the trailing 'by sorry' (or just 'sorry') with the model's proof.
    """
    proof = proof.strip()
    if not proof:
        return None

    stmt = formal_statement.strip()

    if proof.startswith('by'):
        idx = stmt.rfind('by sorry')
        if idx == -1:
            idx = stmt.rfind('sorry')
            if idx == -1:
                combined = stmt + '\n' + proof
            else:
                combined = stmt[:idx] + proof
        else:
            combined = stmt[:idx] + proof
    else:
        idx = stmt.rfind('sorry')
        if idx == -1:
            combined = stmt + '\n' + proof
        else:
            combined = stmt[:idx] + proof

    return f"import Mathlib\n\n{combined}\n"


def _combine_leandojo(theorem_state: str, proof: str) -> Optional[str]:
    """Combine a leandojo/sorrydb theorem state with a proof.

    The theorem_state is a raw goal state like:
        n : Nat
        ⊢ n = n + 1
    We wrap it in an example declaration. Handles multi-goal states
    by taking only the first goal, and correctly parenthesizes each
    hypothesis individually.
    """
    proof = proof.strip()
    if not proof:
        return None

    lines = theorem_state.strip().split('\n')
    goals = []
    hyps = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith('\u22a2'):
            goals.append(line[1:].strip())
        elif line.startswith('| '):
            # Case split goal - treat as an additional goal
            goals.append(line[2:].strip())
        elif ' : ' in line:
            hyps.append(line)

    if not goals:
        return None

    # Use the first goal
    goal = goals[0]

    # Each hypothesis gets its own parenthesized binder
    hyp_parts = []
    for h in hyps:
        hyp_parts.append(f'({h})')
    hyp_str = ' '.join(hyp_parts)

    return f"import Mathlib\n\nexample {hyp_str} : {goal} := {proof}\n"


def _verify_single(lean_content: str, timeout: int = 60) -> Dict[str, Any]:
    """Verify a single Lean proof using a temp file and `lean` directly.

    This function is designed to be called in a subprocess via ProcessPoolExecutor.
    Each call writes to its own temp file, so no locking is needed.
    """
    if lean_content is None:
        return {
            "success": False,
            "feedback": "Empty or invalid proof",
            "error_type": "empty"
        }

    env = _build_lean_env()

    try:
        # Write to a unique temp file (no contention)
        fd, tmppath = tempfile.mkstemp(suffix=".lean", prefix="leanv_")
        try:
            with os.fdopen(fd, 'w') as f:
                f.write(lean_content)

            result = subprocess.run(
                [_LEAN_BIN, tmppath],
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout
            )

            output = result.stderr + result.stdout

            # Exit code 0 but with 'sorry' warning = incomplete proof
            if result.returncode == 0:
                if 'sorry' in output.lower():
                    return {
                        "success": False,
                        "feedback": "Proof contains sorry",
                        "error_type": "incomplete"
                    }
                return {
                    "success": True,
                    "feedback": "",
                    "error_type": None
                }
            else:
                return {
                    "success": False,
                    "feedback": extract_error_message(output),
                    "error_type": parse_lean_error(output)
                }

        finally:
            # Always clean up the temp file
            try:
                os.unlink(tmppath)
            except OSError:
                pass

    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "feedback": "Proof verification timed out",
            "error_type": "timeout"
        }
    except Exception as e:
        return {
            "success": False,
            "feedback": f"Error running Lean: {str(e)}",
            "error_type": "system_error"
        }


def verify_proof(lean_content: str, timeout: int = 60) -> Dict[str, Any]:
    """Verify a single Lean proof. Convenience wrapper around _verify_single."""
    return _verify_single(lean_content, timeout)


def verify_proofs_batch(
    lean_contents: List[Optional[str]],
    timeout: int = 60,
    max_workers: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Verify a batch of Lean proofs in parallel.

    Each proof is written to its own temp file and verified by a separate
    `lean` process. All processes run concurrently up to max_workers.

    Args:
        lean_contents: List of Lean file contents (None entries get score 0).
        timeout: Per-proof timeout in seconds.
        max_workers: Max parallel lean processes. Defaults to LEAN_VERIFY_WORKERS env var or 64.

    Returns:
        List of result dicts, one per input, in the same order.
    """
    if max_workers is None:
        max_workers = _DEFAULT_MAX_WORKERS
    max_workers = min(max_workers, len(lean_contents))

    results = [None] * len(lean_contents)

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {}
        for idx, content in enumerate(lean_contents):
            future = executor.submit(_verify_single, content, timeout)
            future_to_idx[future] = idx

        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                results[idx] = future.result()
            except Exception as e:
                results[idx] = {
                    "success": False,
                    "feedback": f"Verification worker error: {str(e)}",
                    "error_type": "system_error"
                }

    return results


def parse_lean_error(error_output: str) -> str:
    """Parse Lean error output to determine error type."""
    lower = error_output.lower()

    if "syntax error" in lower or "unexpected token" in lower or "unexpected identifier" in lower:
        return "syntax"
    elif "tactic" in lower and "failed" in lower:
        return "tactic"
    elif "type mismatch" in lower or "type error" in lower or "has type" in lower:
        return "type"
    elif "unknown identifier" in lower:
        return "undefined"
    elif "max heartbeat" in lower or "timed out" in lower:
        return "timeout"
    elif "sorries" in lower or "sorry" in lower:
        return "incomplete"
    else:
        return "unknown"


def extract_error_message(error_output: str) -> str:
    """Extract the main error message from Lean output."""
    lines = error_output.split('\n')

    error_lines = []
    for i, line in enumerate(lines):
        if ': error:' in line:
            start = max(0, i)
            end = min(len(lines), i + 8)
            error_lines = lines[start:end]
            break

    if not error_lines:
        for line in lines:
            if 'error:' in line.lower():
                error_lines.append(line)
        if not error_lines:
            error_lines = lines[-5:]

    cleaned = '\n'.join(error_lines)
    cleaned = re.sub(r'trace:.*\n?', '', cleaned)
    return cleaned.strip()[:2000]


def compute_score_with_feedback(
    solution_str: str,
    theorem_state: str,
    data_source: str = "tasksource/leandojo",
    timeout: int = 60
) -> Dict[str, Any]:
    """Compute reward score with detailed feedback for SDPO (single proof).

    Args:
        solution_str: Generated proof (the model output).
        theorem_state: The theorem state/formal statement to prove.
        data_source: Dataset source to determine combination strategy.
        timeout: Timeout in seconds for verification.

    Returns:
        Dictionary with score, feedback, success.
    """
    if data_source in ["internlm/Lean-Workbook"]:
        lean_content = _combine_lean_workbook(theorem_state, solution_str)
    else:
        lean_content = _combine_leandojo(theorem_state, solution_str)

    result = verify_proof(lean_content, timeout)

    return {
        "score": 1.0 if result["success"] else 0.0,
        "feedback": result["feedback"],
        "success": result["success"]
    }


def compute_scores_batch(
    solution_strs: List[str],
    theorem_states: List[str],
    data_sources: List[str],
    timeout: int = 60,
    max_workers: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Compute reward scores for a batch of proofs in parallel.

    Args:
        solution_strs: List of generated proofs.
        theorem_states: List of theorem states / formal statements.
        data_sources: List of dataset source identifiers.
        timeout: Per-proof timeout in seconds.
        max_workers: Max parallel lean processes.

    Returns:
        List of dicts with score, feedback, success.
    """
    lean_contents = []
    for sol, state, ds in zip(solution_strs, theorem_states, data_sources):
        if ds in ["internlm/Lean-Workbook"]:
            lean_contents.append(_combine_lean_workbook(state, sol))
        else:
            lean_contents.append(_combine_leandojo(state, sol))

    results = verify_proofs_batch(lean_contents, timeout=timeout, max_workers=max_workers)

    return [
        {
            "score": 1.0 if r["success"] else 0.0,
            "feedback": r["feedback"],
            "success": r["success"]
        }
        for r in results
    ]


def compute_score(
    solution_str: str,
    ground_truth: str,
    lean_path: str = None,
    timeout: int = 30
) -> float:
    """Compute reward score for a Lean proof (simplified interface).

    Kept for backwards compatibility.
    """
    result = compute_score_with_feedback(solution_str, ground_truth, timeout=timeout)
    return result["score"]
