"""CLI to prepare dataset splits for the GAM vs GA2M study."""

from __future__ import annotations

import argparse
from pathlib import Path

from gam_ga2m.data import load_dataset, save_dataset_splits


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "identifier",
        help=(
            "Dataset name (breast_cancer, heart_disease, wine, diabetes), path to "
            "CSV/ZIP dataset file, path to directory with train/test CSV splits, or "
            "path to UCI heart-disease files."
        ),
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data reserved for testing (default: 0.2)",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=0,
        help="Random seed for the train/test split (default: 0)",
    )
    parser.add_argument(
        "--no-scaling",
        action="store_true",
        help="Disable standardization of numeric features",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory where the prepared dataset should be saved",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    splits = load_dataset(
        args.identifier,
        test_size=args.test_size,
        random_state=args.random_state,
        scale_numeric=not args.no_scaling,
    )
    output_dir = args.output_dir or Path("artifacts/data") / Path(args.identifier).name
    save_dataset_splits(splits, Path(output_dir))
    print(f"Saved dataset splits to {output_dir}")


if __name__ == "__main__":
    main()
