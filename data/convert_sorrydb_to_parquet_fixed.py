#!/usr/bin/env python3
"""Convert SorryDB JSON files to parquet format for SDPO training.

Fixed version: Prompts are stored as list of message dicts (chat format)
instead of plain strings. This matches the expected format for RLHFDataset.
"""

import json
import pandas as pd
from pathlib import Path


def convert_json_to_parquet(json_path: str, parquet_path: str):
    """Convert a SorryDB JSON file to parquet format with correct prompt format.

    Args:
        json_path: Path to input JSON file
        parquet_path: Path to output parquet file
    """
    print(f"Loading {json_path}...")

    with open(json_path, 'r') as f:
        data = json.load(f)

    print(f"Loaded {len(data)} entries")

    # Convert to the correct format
    formatted_data = []
    for entry in data:
        # Extract the prompt (plain string)
        prompt_text = entry.get('prompt', '')

        # Convert to chat message format (list of message dicts)
        messages = [{
            'role': 'user',
            'content': prompt_text
        }]

        formatted_entry = {
            'data_source': entry.get('data_source', 'sorrydb'),
            'prompt': messages,  # List of message dicts, not plain string
            'ability': entry.get('ability', 'lean'),
            'reward_model': entry.get('reward_model', {
                'style': 'lean_sorrydb',
                'ground_truth': entry.get('reward_model', {}).get('ground_truth', ''),
                'goal_state': entry.get('reward_model', {}).get('goal_state', ''),
            }),
            'extra_info': entry.get('extra_info', {}),
            'embedding': entry.get('embedding', None),
            'description': entry.get('description', ''),
            'elo': entry.get('elo', '-'),
            'tests': entry.get('tests'),
        }
        formatted_data.append(formatted_entry)

    # Create pandas DataFrame
    df = pd.DataFrame(formatted_data)

    # Write to parquet
    print(f"Writing to {parquet_path}...")
    df.to_parquet(parquet_path, index=False)

    # Verify
    verify_df = pd.read_parquet(parquet_path)
    print(f"Verification: {len(verify_df)} rows, {len(verify_df.columns)} columns")
    print(f"Sample prompt type: {type(verify_df.iloc[0]['prompt'])}")
    print(f"Sample prompt: {verify_df.iloc[0]['prompt']}")


def main():
    data_dir = Path("datasets/sorrydb")

    # Convert train data
    train_json = data_dir / "train.json"
    train_parquet = data_dir / "train.parquet"
    convert_json_to_parquet(str(train_json), str(train_parquet))

    print()

    # Convert test data
    test_json = data_dir / "test.json"
    test_parquet = data_dir / "test.parquet"
    convert_json_to_parquet(str(test_json), str(test_parquet))

    print("\nConversion complete!")
    print(f"Train: {train_parquet}")
    print(f"Test: {test_parquet}")


if __name__ == "__main__":
    main()
