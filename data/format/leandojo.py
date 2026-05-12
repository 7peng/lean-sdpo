from datasets import Dataset, load_dataset
from typing import Optional


LEAN_PROOF_PROMPT = """Prove the following theorem in Lean 4.

{state}

Provide a complete Lean 4 proof. Start your proof with `by` and use appropriate tactics."""


def _format_leandojo(ex, dataset_name: str) -> dict:
    """Format a LeanDojo example for training.

    The traced_tactics field contains the full proof trace as a list of
    (state_before, tactic, state_after) tuples. We extract the proof as
    a sequence of tactics.

    Output format matches lean_workbook.py / preprocess.py expectations:
    kind, dataset, description, prompt, answer, tests, elo.
    """
    # Extract the initial state (first state_before from the first tactic)
    if ex['traced_tactics']:
        initial_state = ex['traced_tactics'][0]['state_before']
    else:
        initial_state = f"Theorem {ex['full_name']} (no proof trace available)"

    # Extract the proof as a sequence of tactics
    tactics = [t['tactic'] for t in ex['traced_tactics']]

    if tactics:
        proof = "by\n" + "\n".join(tactics)
    else:
        proof = ""

    return {
        "kind": "lean",
        "dataset": dataset_name,
        "description": f"Prove theorem: {ex['full_name']}",
        "prompt": LEAN_PROOF_PROMPT.format(state=initial_state),
        "answer": proof,
        "tests": None,
        "elo": "-",
    }


def load_leandojo(
    dataset_name: str = "tasksource/leandojo",
    split: str = "train",
    min_tactics: int = 1,
    max_tactics: Optional[int] = None,
) -> Dataset:
    """Load LeanDojo dataset (Lean 4 formalized proofs from Mathlib).

    Args:
        dataset_name: HuggingFace dataset name
        split: Which split to load (train/validation/test)
        min_tactics: Minimum number of tactics in a proof (default 1)
        max_tactics: Maximum number of tactics in a proof (None = no limit)

    Returns:
        Dataset with formatted LeanDojo problems
    """
    ds = load_dataset(dataset_name, split=split)

    def filter_by_tactics(ex):
        num_tactics = len(ex['traced_tactics'])
        if min_tactics > 0 and num_tactics < min_tactics:
            return False
        if max_tactics is not None and num_tactics > max_tactics:
            return False
        return True

    original_len = len(ds)
    ds = ds.filter(filter_by_tactics)
    print(f"Filtered from {original_len} to {len(ds)} examples (min_tactics={min_tactics}, max_tactics={max_tactics})")

    formatted_ds = ds.map(
        lambda ex: _format_leandojo(ex, dataset_name=dataset_name),
        remove_columns=ds.column_names,
        desc="Formatting LeanDojo dataset"
    )

    return formatted_ds
