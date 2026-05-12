#!/usr/bin/env python3
"""Load SorryDB dataset and save to parquet format for SDPO training.

Usage:
    python data/load_sorrydb.py --json_path /path/to/SorryDB_2601.json --output_dir datasets/sorrydb
"""

import argparse
import json
from pathlib import Path
from datasets import Dataset
from data.format.sorrydb import load_sorrydb


def main():
    parser = argparse.ArgumentParser(description="Load SorryDB dataset for Lean SDPO training")
    parser.add_argument("--json_path", type=str, required=True, help="Path to SorryDB JSON file")
    parser.add_argument("--output_dir", type=str, default="datasets/sorrydb", help="Output directory")
    parser.add_argument("--test_ratio", type=float, default=0.1, help="Ratio of test samples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splitting")
    parser.add_argument("--max_samples", type=int, default=None, help="Maximum samples to load (None = all)")

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading SorryDB from {args.json_path}...")
    ds = load_sorrydb(args.json_path, max_samples=args.max_samples)

    # Split into train and test
    test_size = int(len(ds) * args.test_ratio)
    train_size = len(ds) - test_size

    print(f"Splitting dataset: {train_size} train, {test_size} test")

    # Use the dataset's split method
    split_ds = ds.train_test_split(test_size=test_size, seed=args.seed)
    train_ds = split_ds["train"]
    test_ds = split_ds["test"]

    # Save to JSON
    train_json_path = output_dir / "train.json"
    test_json_path = output_dir / "test.json"

    print(f"Saving training data to {train_json_path}...")
    with open(train_json_path, 'w') as f:
        json.dump(train_ds.to_list(), f, indent=2, ensure_ascii=False)

    print(f"Saving test data to {test_json_path}...")
    with open(test_json_path, 'w') as f:
        json.dump(test_ds.to_list(), f, indent=2, ensure_ascii=False)

    print(f"\nDataset loaded successfully!")
    print(f"  Train: {len(train_ds)} samples -> {train_json_path}")
    print(f"  Test: {len(test_ds)} samples -> {test_json_path}")
    print(f"\nNext step: Run preprocessing to convert to parquet")
    print(f"  python data/preprocess.py --data_source {args.output_dir}")


if __name__ == "__main__":
    main()
