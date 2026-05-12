#!/usr/bin/env python3
"""Convert SorryDB JSON files to parquet format for SDPO training."""

import json
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path


def convert_json_to_parquet(json_path: str, parquet_path: str):
    """Convert a JSON file to parquet format with large_string support.

    Args:
        json_path: Path to input JSON file
        parquet_path: Path to output parquet file
    """
    print(f"Loading {json_path}...")

    with open(json_path, 'r') as f:
        data = json.load(f)

    print(f"Loaded {len(data)} entries")

    # Extract all unique keys from the data
    all_keys = set()
    for entry in data:
        all_keys.update(entry.keys())

    # Define schema with large_string for text fields
    schema_fields = []
    for key in sorted(all_keys):
        if key in ['prompt', 'data_source', 'ability', 'description', 'elo']:
            schema_fields.append(pa.field(key, pa.large_string()))
        elif key == 'reward_model':
            # Handle nested reward_model structure
            schema_fields.append(pa.field(key, pa.struct([
                pa.field('style', pa.large_string()),
                pa.field('ground_truth', pa.large_string()),
            ])))
        elif key == 'extra_info':
            # Handle nested extra_info as JSON string
            schema_fields.append(pa.field(key, pa.large_string()))
        else:
            schema_fields.append(pa.field(key, pa.large_string()))

    schema = pa.schema(schema_fields)

    # Build arrays for each column
    arrays = {}
    for key in sorted(all_keys):
        if key == 'reward_model':
            values = []
            for entry in data:
                rm = entry.get('reward_model', {})
                values.append({
                    'style': rm.get('style', ''),
                    'ground_truth': rm.get('ground_truth', ''),
                })
            arrays[key] = pa.array(values, type=pa.struct([
                pa.field('style', pa.large_string()),
                pa.field('ground_truth', pa.large_string()),
            ]))
        elif key == 'extra_info':
            # Convert extra_info to JSON string
            values = []
            for entry in data:
                ei = entry.get('extra_info', {})
                values.append(json.dumps(ei, ensure_ascii=False))
            arrays[key] = pa.array(values, type=pa.large_string())
        else:
            values = [entry.get(key, '') for entry in data]
            arrays[key] = pa.array(values, type=pa.large_string())

    # Create table
    table = pa.Table.from_arrays(
        [arrays[key] for key in sorted(all_keys)],
        schema=schema
    )

    # Write to parquet
    print(f"Writing to {parquet_path}...")
    pq.write_table(table, parquet_path)

    # Verify
    verify_table = pq.read_table(parquet_path)
    print(f"Verification: {len(verify_table)} rows, {len(verify_table.columns)} columns")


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
