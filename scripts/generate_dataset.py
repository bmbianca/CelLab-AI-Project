"""CLI entrypoint to generate the Game of Life attractor prediction dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cellab.dataset import generate_dataset


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for dataset generation."""
    parser = argparse.ArgumentParser(
        description="Generate Game of Life trajectory dataset for CelLab D3.",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=10000,
        help="Number of trajectories to simulate (default: 10000).",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=16,
        help="Grid width and height (default: 16).",
    )
    parser.add_argument(
        "--tmax",
        type=int,
        default=1000,
        help="Maximum generations per trajectory before skipping (default: 1000).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=20,
        help="Horizon K for binary label steps_left <= K (default: 20).",
    )
    parser.add_argument(
        "--snapshots",
        type=int,
        default=4,
        help="Snapshots sampled per trajectory in 0..t_enter (default: 4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Master RNG seed for reproducibility (default: 0).",
    )
    parser.add_argument(
        "--out",
        type=str,
        required=True,
        help="Output directory for samples.npz, labels.csv, trajectories.csv, meta.json.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    meta = generate_dataset(
        n=args.n,
        size=args.size,
        t_max=args.tmax,
        k=args.k,
        snapshots=args.snapshots,
        seed=args.seed,
        out_dir=args.out,
    )

    print(
        f"Generated {meta['num_samples']} samples "
        f"(trajectories={meta['num_trajectories']}, "
        f"skipped={meta['skipped_trajectories']}) | "
        f"positive_ratio={meta['positive_ratio']:.4f} | "
        f"time={meta['generation_time_s']:.3f}s "
        f"({meta['ms_per_trajectory']:.2f} ms/traj)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
