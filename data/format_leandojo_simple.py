"""Reformat LeanDojo dataset to match SorryDB format for training.

This script converts the LeanDojo dataset from chat message format to plain text format,
matching the SorryDB format that works with the training pipeline.
"""

import json
import pandas as pd
from datasets import Dataset
from typing import Optional, Dict, Any
import sys


LEAN_PROOF_PROMPT = """Prove the following theorem in Lean 4.

{state}

Provide a complete Lean 4 proof. Start your proof with `by` and use appropriate tactics."""


def _format_leandojo_simple(ex, dataset_name: str) -> dict:
    """Format a LeanDojo example for training in plain text format (like SorryDB).

    The key difference from the original format is that we store the prompt as a plain
    string, not as a list of message dicts. This matches the SorryDB format that works
    with the training pipeline.
    """
    # Extract the initial state (first state_before from the first tactic)
    if ex['traced_tactics']:
        initial_state = ex['traced_tactics'][0]['state_before']
    else:
        # If no tactics, this is a theorem with no proof (axiom/definition)
        initial_state = f"Theorem {ex['full_name']} (no proof trace available)"

    # Extract the proof as a sequence of tactics
    tactics = []
    for tactic_trace in ex['traced_tactics']:
        tactics.append(tactic_trace['tactic'])

    # Format the proof as a Lean proof (by <tactics>)
    if tactics:
        proof = "by\n" + "\n".join(tactics)
    else:
        proof = ""  # No proof needed (axiom/definition)

    # Format the prompt as a plain string (NOT a list of message dicts)
    prompt = LEAN_PROOF_PROMPT.format(state=initial_state)

    return {
        "data_source": dataset_name,
        "prompt": prompt,  # Plain string, not list of dicts
        "ability": "lean",
        "reward_model": {
            "style": "lean",
            "ground_truth": proof
        },
        "extra_info": {
            "full_name": ex.get('full_name', ''),
            "file_path": ex.get('file_path', ''),
            "repo": ex.get('repo', ''),
        }
    }


def load_and_format_leandojo(
    input_json: str,
    output_parquet: str,
    dataset_name: str = "tasksource/leandojo",
    min_tactics: int = 1,
    max_tactics: Optional[int] = None,
):
    """Load and format LeanDojo dataset to plain text format.

    Args:
        input_json: Path to input JSON file
        output_parquet: Path to output parquet file (without .parquet extension)
        dataset_name: Name of the dataset
        min_tactics: Minimum number of tactics in a proof
        max_tactics: Maximum number of tactics in a proof
    """
    print(f"Loading LeanDojo data from {input_json}...")

    with open(input_json, 'r') as f:
        data = json.load(f)

    # Handle both list and dict formats
    if isinstance(data, dict):
        # Assume it has a 'data' or similar key
        if 'data' in data:
            examples = data['data']
        elif 'train' in data:
            examples = data['train']
        else:
            examples = list(data.values())
    else:
        examples = data

    print(f"Loaded {len(examples)} examples")

    # Filter by tactics count
    def filter_by_tactics(ex):
        num_tactics = len(ex.get('traced_tactics', []))
        if min_tactics > 0 and num_tactics < min_tactics:
            return False
        if max_tactics is not None and num_tactics > max_tactics:
            return False
        return True

    original_len = len(examples)
    examples = [ex for ex in examples if filter_by_tactics(ex)]
    print(f"Filtered from {original_len} to {len(examples)} examples")

    # Format the dataset
    formatted_entries = []
    for ex in examples:
        try:
            formatted = _format_leandojo_simple(ex, dataset_name=dataset_name)
            formatted_entries.append(formatted)
        except Exception as e:
            print(f"Error formatting example: {e}")
            continue

    print(f"Formatted {len(formatted_entries)} entries")

    # Create pandas DataFrame and save to parquet
    df = pd.DataFrame(formatted_entries)
    print(f"DataFrame shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")

    # Save to parquet
    df.to_parquet(f"{output_parquet}.parquet", index=False)
    print(f"Saved to {output_parquet}.parquet")

    # Also save to JSON for reference
    with open(f"{output_parquet}.json", 'w') as f:
        json.dump(formatted_entries, f, indent=2)
    print(f"Saved to {output_parquet}.json")

    return df


if __name__ == "__main__":
    input_json = "/lfs/skampere1/0/eshaanb/lean-sdpo/datasets/leandojo/train.json"
    output_parquet = "/lfs/skampere1/0/eshaanb/lean-sdpo/datasets/leandojo/train_simple"

    if len(sys.argv) > 1:
        input_json = sys.argv[1]
    if len(sys.argv) > 2:
        output_parquet = sys.argv[2]

    load_and_format_leandojo(input_json, output_parquet)

    print("\nDone! Sample entry:")
    df = pd.read_parquet(f"{output_parquet}.parquet")
    sample = df.iloc[0]
    print(f"Prompt type: {type(sample['prompt'])}")
    print(f"Prompt value: {sample['prompt'][:200]}...")
    print(f"Reward model: {sample['reward_model']}")
