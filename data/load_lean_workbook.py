#!/usr/bin/env python
"""Download and prepare the Lean-Workbook dataset for training.

Usage:
    python data/load_lean_workbook.py [--max_samples N] [--output_dir DIR]
"""

import argparse
import json
import os
from pathlib import Path

# Add parent directory to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from format.lean_workbook import load_lean_workbook


def main():
    parser = argparse.ArgumentParser(description="Load and prepare Lean-Workbook dataset")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="datasets/lean_workbook",
        help="Output directory for the prepared dataset",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="internlm/Lean-Workbook",
        help="HuggingFace dataset name",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Maximum number of samples to load (default: all)",
    )
    parser.add_argument(
        "--min_tactics",
        type=int,
        default=1,
        help="Minimum number of tactics in a proof (default: 1)",
    )
    parser.add_argument(
        "--max_tactics",
        type=int,
        default=None,
        help="Maximum number of tactics in a proof (default: no limit)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="Dataset split to load (default: train)",
    )

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    print(f"Loading Lean-Workbook from {args.dataset_name}...")
    ds = load_lean_workbook(
        dataset_name=args.dataset_name,
        split=args.split,
        min_tactics=args.min_tactics,
        max_tactics=args.max_tactics,
        max_samples=args.max_samples,
    )

    # Save as JSON
    output_file = output_dir / f"{args.split}.json"
    print(f"Saving to {output_file}...")

    # Convert to list of dicts for JSON serialization
    data_list = list(ds)

    with open(output_file, "w") as f:
        json.dump(data_list, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(data_list)} samples to {output_file}")
    print(f"Dataset directory: {output_dir}")


if __name__ == "__main__":
    main()
