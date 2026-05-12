"""SorryDB dataset loader for Lean SDPO training.

SorryDB contains ~5,663 "sorry" statements (incomplete proofs) from public
Lean 4 repositories. These are open theorem-proving challenges where the
goal state is known but the proof is missing.

For SDPO training, we use the Lean compiler as the verifier instead of
comparing to ground truth proofs.
"""

import json
from datasets import Dataset
from typing import Optional, Dict, Any


SORRYDB_PROMPT = """Prove the following theorem in Lean 4.

{goal_state}

Provide a complete Lean 4 proof. Start your proof with `by` and use appropriate tactics."""


def _format_sorrydb(entry: Dict[str, Any], dataset_name: str) -> dict:
    """Format a SorryDB entry for training.

    Args:
        entry: A single SorryDB entry containing repo, location, debug_info, metadata, id
        dataset_name: Name of the dataset

    Returns:
        Formatted dictionary for SDPO training
    """
    # Extract the goal state (theorem to prove)
    goal_state = entry.get('debug_info', {}).get('goal', '')

    # Format the goal state for better presentation
    # The goal state uses unicode subscripts which should be preserved
    prompt = SORRYDB_PROMPT.format(goal_state=goal_state)

    # For SorryDB, there's no ground truth proof - these are open problems
    # The reward will be determined by Lean compilation, not ground truth comparison
    return {
        "data_source": dataset_name,
        "prompt": prompt,
        "ability": "lean",
        "reward_model": {
            "style": "lean_sorrydb",  # Custom style for SorryDB
            "ground_truth": "",  # Empty - no ground truth available
            "goal_state": goal_state,  # Store goal state for verification
        },
        "extra_info": {
            "sorry_id": entry.get('id', ''),
            "repo": entry.get('repo', {}),
            "location": entry.get('location', {}),
            "goal_state": goal_state,
            "url": entry.get('debug_info', {}).get('url', ''),
            "lean_version": entry.get('repo', {}).get('lean_version', ''),
            "inclusion_date": entry.get('metadata', {}).get('inclusion_date', ''),
        },
        # Legacy fields (not used by SDPO but kept for compatibility)
        "description": f"Prove theorem: {entry.get('id', '')[:16]}...",
        "elo": "-",
        "tests": None,
    }


def load_sorrydb(
    json_path: str,
    max_samples: Optional[int] = None,
) -> Dataset:
    """Load SorryDB dataset from a local JSON file.

    The SorryDB dataset contains "sorry" statements (incomplete proofs) from
    public Lean 4 repositories. Each entry has a goal state that needs to be proved.

    Args:
        json_path: Path to the SorryDB JSON file (e.g., SorryDB_2601.json)
        max_samples: Maximum number of entries to load (None = all available)

    Returns:
        Dataset with formatted SorryDB problems
    """
    print(f"Loading SorryDB from {json_path}...")

    with open(json_path, 'r') as f:
        data = json.load(f)

    # Extract the sorries array
    sorries = data.get('sorries', [])
    print(f"Loaded {len(sorries)} sorry entries")

    # Limit samples if specified
    if max_samples is not None:
        sorries = sorries[:max_samples]
        print(f"Limited to {len(sorries)} samples")

    # Format the dataset
    formatted_entries = []
    for entry in sorries:
        formatted = _format_sorrydb(entry, dataset_name="sorrydb")
        formatted_entries.append(formatted)

    # Convert to HuggingFace Dataset
    ds = Dataset.from_list(formatted_entries)

    print(f"Created dataset with {len(ds)} formatted entries")

    return ds


if __name__ == "__main__":
    # Test the loader
    import sys

    json_path = "/tmp/sorrydb/data/SorryDB_2601/SorryDB_2601.json"

    if len(sys.argv) > 1:
        json_path = sys.argv[1]

    print("Loading SorryDB dataset...")
    ds = load_sorrydb(json_path, max_samples=5)

    print(f"\nLoaded {len(ds)} samples")
    print("\nSample entry:")
    print(json.dumps(ds[0], indent=2, default=str))
