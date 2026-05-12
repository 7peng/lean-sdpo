from datasets import Dataset, load_dataset
from typing import Optional, List
from collections import defaultdict
import pandas as pd


LEAN_PROOF_PROMPT = """Prove the following theorem in Lean 4.

{formal_statement}

Provide a complete Lean 4 proof. Start your proof with `by` and use appropriate tactics."""


def _group_tactics_by_proof(ds: Dataset) -> List[dict]:
    """Group individual tactic entries into complete proofs.

    Args:
        ds: Dataset of individual tactics

    Returns:
        List of complete proofs with all tactics
    """
    # Convert to pandas for easier grouping
    df = ds.to_pandas()

    # Group by id to collect all tactics for each proof
    proof_groups = defaultdict(list)
    for idx, row in df.iterrows():
        proof_groups[row['id']].append(row.to_dict())

    # Convert to list of complete proofs
    complete_proofs = []
    for proof_id, tactics in proof_groups.items():
        # Sort by index to maintain order (dataset should be ordered, but let's verify)
        tactics = sorted(tactics, key=lambda x: x.get('index', idx))

        # Create a merged proof entry
        complete_proof = {
            'id': proof_id,
            'tactics': tactics,
            'num_tactics': len(tactics),
            'status': tactics[0]['status'] if tactics else 'unknown',
            'natural_language_statement': tactics[0]['natural_language_statement'] if tactics else '',
            'formal_statement': tactics[0]['formal_statement'] if tactics else '',
            'answer': tactics[0]['answer'] if tactics else '',
        }
        complete_proofs.append(complete_proof)

    return complete_proofs


def _format_lean_workbook(ex, dataset_name: str) -> dict:
    """Format a Lean-Workbook example for training.

    The tactics field contains the full proof trace as a list of
    individual tactic entries. We extract the proof as a sequence of tactics.
    """
    # Use the formal statement as the prompt (the theorem to prove)
    formal_statement = ex['formal_statement']

    # Extract the proof as a sequence of tactics
    tactics = []
    for tactic_entry in ex['tactics']:
        tactics.append(tactic_entry['tactic'])

    # Format the proof as a Lean proof (by <tactics>)
    if tactics:
        proof = "by\n" + "\n".join(tactics)
    else:
        proof = ""  # No proof needed

    # Match the expected format for the reward function
    # The 'answer' field becomes the 'ground_truth' for reward computation
    return {
        "data_source": dataset_name,  # this decides the reward function to use
        "prompt": formal_statement,   # the theorem to prove
        "ability": "lean",             # reward style
        "reward_model": {
            "style": "lean",
            "ground_truth": proof,     # the proof (solution) to evaluate against
        },
        "extra_info": {
            "proof_id": ex['id'],
            "natural_language_statement": ex['natural_language_statement'],
            "formal_statement": ex['formal_statement'],
            "status": ex['status'],
            "num_tactics": ex['num_tactics'],
            "answer": ex['answer'],
        },
        # Legacy fields (not used by SDPO but kept for compatibility)
        "description": f"Prove theorem: {ex['id']}",
        "elo": "-",
        "tests": None,
    }


def load_lean_workbook(
    dataset_name: str = "internlm/Lean-Workbook",
    split: str = "train",
    min_tactics: int = 1,
    max_tactics: Optional[int] = None,
    max_samples: Optional[int] = None,
) -> Dataset:
    """Load Lean-Workbook dataset (Lean 4 formalized proofs from workbooks).

    The Lean-Workbook dataset contains individual tactic steps that need to be
    grouped together to form complete proofs. This function handles the
    grouping and formatting.

    Args:
        dataset_name: HuggingFace dataset name
        split: Which split to load (train/validation/test)
        min_tactics: Minimum number of tactics in a proof (default 1 to exclude non-proved theorems)
        max_tactics: Maximum number of tactics in a proof (None = no limit)
        max_samples: Maximum number of proofs to load (None = all available)

    Returns:
        Dataset with formatted Lean-Workbook problems
    """
    # Load the full dataset
    print(f"Loading {dataset_name} ({split})...")
    ds = load_dataset(dataset_name, split=split)
    print(f"Loaded {len(ds)} individual tactic entries")

    # Group tactics by proof ID
    print("Grouping tactics by proof ID...")
    complete_proofs = _group_tactics_by_proof(ds)
    print(f"Found {len(complete_proofs)} complete proofs")

    # Filter by number of tactics
    def filter_by_tactics(ex):
        num_tactics = ex['num_tactics']
        if min_tactics > 0 and num_tactics < min_tactics:
            return False
        if max_tactics is not None and num_tactics > max_tactics:
            return False
        return True

    original_len = len(complete_proofs)
    complete_proofs = [ex for ex in complete_proofs if filter_by_tactics(ex)]
    print(f"Filtered from {original_len} to {len(complete_proofs)} proofs (min_tactics={min_tactics}, max_tactics={max_tactics})")

    # Limit samples if specified
    if max_samples is not None:
        complete_proofs = complete_proofs[:max_samples]
        print(f"Limited to {len(complete_proofs)} samples")

    # Convert to HuggingFace Dataset
    ds = Dataset.from_list(complete_proofs)

    # Format the dataset
    formatted_ds = ds.map(
        lambda ex: _format_lean_workbook(ex, dataset_name=dataset_name),
        remove_columns=ds.column_names,
        desc="Formatting Lean-Workbook dataset"
    )

    return formatted_ds


if __name__ == "__main__":
    # Test the loader
    print("Loading Lean-Workbook dataset...")
    ds = load_lean_workbook(max_samples=10)

    print(f"\nLoaded {len(ds)} samples")
    print("\nSample entry:")
    import json
    print(json.dumps(ds[0], indent=2, default=str))
