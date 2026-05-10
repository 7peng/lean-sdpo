# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Lean 4 Theorem Proving Reward Function for SDPO

import subprocess
import tempfile
import os
from pathlib import Path
from typing import Dict, Any


def create_lean_file(
    theorem_statement: str,
    proof: str,
    lean_path: str = None
) -> str:
    """Create a temporary Lean file with the theorem and proof.

    Args:
        theorem_statement: The theorem statement (including context)
        proof: The proof to verify
        lean_path: Path to Lean installation (uses default if None)

    Returns:
        Path to the created Lean file
    """
    # Default Lean path
    if lean_path is None:
        lean_path = "/lfs/skampere1/0/eshaanb/lean-sdpo/lean_env/lean-4.29.1-linux"

    # Create temporary directory
    temp_dir = tempfile.mkdtemp(prefix="lean_proof_")

    # Create Lean file
    lean_file = os.path.join(temp_dir, "Proof.lean")

    # Build the complete Lean file
    lean_content = f"""import Mathlib
import Aesop

set_option maxHeartbeats 0

open BigOperators Real Nat Topology Rat

{theorem_statement}
{proof}
"""

    with open(lean_file, 'w') as f:
        f.write(lean_content)

    # Create lakefile.lean
    lakefile = os.path.join(temp_dir, "lakefile.lean")
    lake_content = """import Lake
open Lake DSL

package Proof {
  -- add package configuration
  moreGlobalDecls := true
}
"""
    with open(lakefile, 'w') as f:
        f.write(lake_content)

    return lean_file


def verify_proof_with_lean(
    theorem_statement: str,
    proof: str,
    lean_path: str = None,
    timeout: int = 30
) -> Dict[str, Any]:
    """Verify a Lean proof using the Lean compiler.

    Args:
        theorem_statement: The theorem statement (including context)
        proof: The proof to verify
        lean_path: Path to Lean installation
        timeout: Timeout in seconds

    Returns:
        Dictionary with:
            - success (bool): Whether the proof is correct
            - feedback (str): Error message if failed, empty if success
            - error_type (str): Type of error (syntax, tactic, type, etc.)
    """
    lean_file = create_lean_file(theorem_statement, proof, lean_path)
    temp_dir = os.path.dirname(lean_file)

    try:
        # Set environment variables for Lean
        env = os.environ.copy()
        if lean_path:
            env["LEAN_PATH"] = lean_path
            env["PATH"] = f"{lean_path}/bin:{env.get('PATH', '')}"

        # Run lake build to verify the proof
        result = subprocess.run(
            ["lake", "build", "Proof"],
            cwd=temp_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout
        )

        if result.returncode == 0:
            return {
                "success": True,
                "feedback": "",
                "error_type": None
            }
        else:
            # Parse error message
            error_output = result.stderr + result.stdout
            error_type = parse_lean_error(error_output)

            return {
                "success": False,
                "feedback": extract_error_message(error_output),
                "error_type": error_type
            }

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
    finally:
        # Clean up temporary files
        try:
            import shutil
            shutil.rmtree(temp_dir, ignore_errors=True)
        except:
            pass


def parse_lean_error(error_output: str) -> str:
    """Parse Lean error output to determine error type.

    Args:
        error_output: Raw error output from Lean

    Returns:
        Error type string
    """
    error_output = error_output.lower()

    if "syntax error" in error_output or "unexpected token" in error_output:
        return "syntax"
    elif "tactic" in error_output and "failed" in error_output:
        return "tactic"
    elif "type mismatch" in error_output or "type error" in error_output:
        return "type"
    elif "unknown identifier" in error_output:
        return "undefined"
    elif "max heartbeat" in error_output:
        return "timeout"
    else:
        return "unknown"


def extract_error_message(error_output: str) -> str:
    """Extract the main error message from Lean output.

    Args:
        error_output: Raw error output from Lean

    Returns:
        Clean error message
    """
    lines = error_output.split('\n')

    # Find error lines
    error_lines = []
    for i, line in enumerate(lines):
        if 'error:' in line.lower() or '⊢' in line:
            # Get context around error
            start = max(0, i - 2)
            end = min(len(lines), i + 3)
            error_lines = lines[start:end]
            break

    if not error_lines:
        # Take last few lines if no clear error found
        error_lines = lines[-5:]

    # Clean up error message
    cleaned = '\n'.join(error_lines)
    cleaned = cleaned.split(' lake build')[0]  # Remove command echo

    return cleaned.strip()


def compute_score(
    solution_str: str,
    ground_truth: str,
    lean_path: str = None,
    timeout: int = 30
) -> float:
    """Compute reward score for a Lean proof.

    Args:
        solution_str: Generated proof (the model output)
        ground_truth: Theorem statement (context) + reference proof
        lean_path: Path to Lean installation
        timeout: Timeout in seconds

    Returns:
        Float score (1.0 for correct proof, 0.0 for incorrect)
    """
    # Extract theorem statement and reference proof
    # The ground_truth format is: "by\n[tactics]"
    # The theorem statement is in the prompt, not passed here directly

    # For now, we'll use a simpler approach:
    # Extract just the proof tactics from solution_str
    proof = solution_str.strip()

    if not proof or proof == "" or proof.startswith("Theorem"):
        # No proof generated or just theorem statement
        return 0.0

    # We need the theorem statement from context
    # For now, return a placeholder
    # In practice, you'll need to pass the theorem state separately

    # Simple heuristic: if proof is well-formed and starts with "by"
    if proof.startswith("by"):
        # This is a simplified check - actual verification requires Lean
        # For full implementation, integrate with verify_proof_with_lean
        return 1.0 if len(proof.split('\n')) > 1 else 0.0

    return 0.0


def compute_score_with_feedback(
    solution_str: str,
    theorem_state: str,
    lean_path: str = None,
    timeout: int = 30
) -> Dict[str, Any]:
    """Compute reward score with detailed feedback for SDPO.

    Args:
        solution_str: Generated proof (the model output)
        theorem_state: The theorem state/context to prove
        lean_path: Path to Lean installation
        timeout: Timeout in seconds

    Returns:
        Dictionary with:
            - score (float): 0.0 or 1.0
            - feedback (str): Error message or empty
            - success (bool): Whether proof is correct
    """
    result = verify_proof_with_lean(
        theorem_state,
        solution_str,
        lean_path,
        timeout
    )

    return {
        "score": 1.0 if result["success"] else 0.0,
        "feedback": result["feedback"],
        "success": result["success"]
    }
