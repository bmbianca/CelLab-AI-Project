"""Generate exploratory dataset plots and timing benchmarks for CelLab D3."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cellab.dataset import generate_dataset

_BENCHMARK_SIZES = (1000, 5000, 10000)
_SPLIT_ORDER = ("train", "val", "test")
_SPLIT_LABELS = {"train": "Train", "val": "Validare", "test": "Test"}


def _load_dataset_tables(
    data_dir: Path,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, Any]]:
    """Read ``meta.json``, ``trajectories.csv``, and ``labels.csv`` from *data_dir*."""
    meta_path = data_dir / "meta.json"
    traj_path = data_dir / "trajectories.csv"
    labels_path = data_dir / "labels.csv"

    for required in (meta_path, traj_path, labels_path):
        if not required.is_file():
            raise FileNotFoundError(f"Missing required dataset file: {required}")

    with meta_path.open("r", encoding="utf-8") as fh:
        meta: dict[str, Any] = json.load(fh)

    t_enter_list: list[int] = []
    period_list: list[int] = []
    with traj_path.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            t_enter_list.append(int(row["t_enter"]))
            period_list.append(int(row["period"]))

    if not t_enter_list:
        raise ValueError(f"No trajectory rows found in {traj_path}.")

    steps_left_list: list[int] = []
    label_list: list[int] = []
    split_list: list[str] = []
    with labels_path.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            steps_left_list.append(int(row["steps_left"]))
            label_list.append(int(row["label"]))
            split_list.append(row["split"])

    if not steps_left_list:
        raise ValueError(f"No sample rows found in {labels_path}.")

    trajectories = {
        "t_enter": np.asarray(t_enter_list, dtype=np.int64),
        "period": np.asarray(period_list, dtype=np.int64),
    }
    labels = {
        "steps_left": np.asarray(steps_left_list, dtype=np.int64),
        "label": np.asarray(label_list, dtype=np.int64),
        "split": np.asarray(split_list, dtype=str),
    }
    return meta, trajectories, labels


def _plot_t_enter(t_enter: np.ndarray, out_path: Path) -> None:
    """Save histogram of ``t_enter`` with median and mean annotations."""
    median_val = float(np.median(t_enter))
    mean_val = float(np.mean(t_enter))

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.hist(
        t_enter,
        bins=50,
        color="#2b6cb0",
        edgecolor="white",
        linewidth=0.6,
        alpha=0.88,
    )
    ax.axvline(
        median_val,
        color="#dd6b20",
        linestyle="--",
        linewidth=2.0,
        label=f"Mediană = {median_val:.1f}",
    )
    ax.axvline(
        mean_val,
        color="#c53030",
        linestyle="-.",
        linewidth=2.0,
        label=f"Medie = {mean_val:.1f}",
    )
    ax.set_title("Distribuția timpului de intrare în regim (t_enter)")
    ax.set_xlabel("Generația t_enter")
    ax.set_ylabel("Număr de traiectorii")
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_periods(periods: np.ndarray, out_path: Path) -> None:
    """Save bar chart of period categories with counts and percentages."""
    count_1 = int(np.count_nonzero(periods == 1))
    count_2 = int(np.count_nonzero(periods == 2))
    count_64 = int(np.count_nonzero(periods == 64))
    count_other = int(len(periods) - count_1 - count_2 - count_64)

    categories = ["1 (stabil)", "2 (oscilator)", "64 (planor)", "Altele"]
    counts = [count_1, count_2, count_64, count_other]
    total = len(periods)
    colors = ["#2f855a", "#3182ce", "#805ad5", "#718096"]

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    bars = ax.bar(
        categories,
        counts,
        color=colors,
        edgecolor="#2d3748",
        linewidth=0.7,
        width=0.6,
    )
    ax.set_ylim(0, max(counts) * 1.18 if counts else 1)

    for bar, count in zip(bars, counts):
        pct = 100.0 * count / total
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(counts) * 0.02,
            f"{count}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    ax.set_title("Distribuția perioadelor atractorilor")
    ax.set_xlabel("Categorie perioadă")
    ax.set_ylabel("Număr de traiectorii")
    ax.grid(True, axis="y", linestyle=":", alpha=0.55)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_splits(labels: dict[str, np.ndarray], k_threshold: int, out_path: Path) -> None:
    """Save grouped bar chart of class balance across train/val/test."""
    split_arr = labels["split"]
    label_arr = labels["label"]

    neg_counts: list[int] = []
    pos_counts: list[int] = []
    pos_pcts: list[float] = []

    for split_name in _SPLIT_ORDER:
        mask = split_arr == split_name
        split_labels = label_arr[mask]
        pos = int(np.count_nonzero(split_labels == 1))
        neg = int(np.count_nonzero(split_labels == 0))
        total = pos + neg
        neg_counts.append(neg)
        pos_counts.append(pos)
        pos_pcts.append((100.0 * pos / total) if total > 0 else 0.0)

    x = np.arange(len(_SPLIT_ORDER))
    width = 0.34
    offset = 0.20
    max_bar = max(neg_counts + pos_counts) if (neg_counts or pos_counts) else 1

    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    bars_neg = ax.bar(
        x - offset,
        neg_counts,
        width,
        label=f"label = 0 (steps_left > {k_threshold})",
        color="#4a5568",
        edgecolor="white",
    )
    bars_pos = ax.bar(
        x + offset,
        pos_counts,
        width,
        label=f"label = 1 (steps_left ≤ {k_threshold})",
        color="#3182ce",
        edgecolor="white",
    )

    ax.set_ylim(0, max_bar * 1.22)

    for bar, count in zip(bars_neg, neg_counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max_bar * 0.015,
            f"{count}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    for bar, count, pct in zip(bars_pos, pos_counts, pos_pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max_bar * 0.015,
            f"{count}\n({pct:.1f}% poz.)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#1a365d",
            fontweight="bold",
        )

    ax.set_xticks(x, [_SPLIT_LABELS[s] for s in _SPLIT_ORDER])
    ax.set_title("Distribuția claselor pe split-uri (train / val / test)")
    ax.set_xlabel("Split")
    ax.set_ylabel("Număr de exemple")
    ax.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_steps_left(
    steps_left: np.ndarray,
    k_threshold: int,
    out_path: Path,
) -> None:
    """Save histogram of ``steps_left`` with vertical threshold line at *K*."""
    pos_ratio = 100.0 * float(np.mean(steps_left <= k_threshold))

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.hist(
        steps_left,
        bins=50,
        color="#38a169",
        edgecolor="white",
        linewidth=0.6,
        alpha=0.88,
    )
    ax.axvline(
        k_threshold,
        color="#c53030",
        linestyle="--",
        linewidth=2.2,
        label=f"Prag K = {k_threshold} ({pos_ratio:.1f}% pozitive)",
    )
    ax.set_title("Distribuția numărului de generații rămase (steps_left)")
    ax.set_xlabel("steps_left = t_enter - t")
    ax.set_ylabel("Număr de exemple")
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def run_benchmark(
    *,
    size: int,
    t_max: int,
    k_threshold: int,
    snapshots: int,
) -> list[tuple[int, float, float]]:
    """Measure generation time for N = 1000, 5000, 10000 in temp folders."""
    results: list[tuple[int, float, float]] = []
    for n_traj in _BENCHMARK_SIZES:
        with tempfile.TemporaryDirectory() as tmp_dir:
            t0 = time.perf_counter()
            generate_dataset(
                n=n_traj,
                size=size,
                t_max=t_max,
                k=k_threshold,
                snapshots=snapshots,
                seed=0,
                out_dir=tmp_dir,
            )
            elapsed_s = time.perf_counter() - t0
        ms_per_traj = (elapsed_s * 1000.0) / n_traj
        results.append((n_traj, elapsed_s, ms_per_traj))
    return results


def format_timing_markdown(results: list[tuple[int, float, float]]) -> str:
    """Format timing benchmark results as a Markdown table."""
    lines = [
        "| N | Timp total (s) | ms / traiectorie |",
        "|---:|---:|---:|",
    ]
    for n_traj, elapsed_s, ms_per_traj in results:
        lines.append(f"| {n_traj} | {elapsed_s:.2f} | {ms_per_traj:.2f} |")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for dataset statistics and benchmarks."""
    parser = argparse.ArgumentParser(
        description="Compute dataset plots and timing benchmarks for CelLab D3.",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/gol16_v1",
        help="Input dataset directory (default: data/gol16_v1).",
    )
    parser.add_argument(
        "--figures-dir",
        type=str,
        default="reports/figures",
        help="Output directory for PNG charts and timing table (default: reports/figures).",
    )
    parser.add_argument(
        "--skip-benchmark",
        action="store_true",
        help="Skip timing benchmark runs for N = 1000, 5000, 10000.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    data_dir = Path(args.data)
    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    meta, trajectories, labels = _load_dataset_tables(data_dir)
    k_threshold = int(meta.get("K", 20))
    size = int(meta.get("size", 16))
    t_max = int(meta.get("T_max", 1000))
    snapshots = int(meta.get("snapshots", 4))

    _plot_t_enter(trajectories["t_enter"], figures_dir / "data_t_enter.png")
    _plot_periods(trajectories["period"], figures_dir / "data_periods.png")
    _plot_splits(labels, k_threshold, figures_dir / "data_splits.png")
    _plot_steps_left(labels["steps_left"], k_threshold, figures_dir / "data_steps_left.png")

    print(f"Saved 4 PNG figures (300 DPI) in {figures_dir}")

    if not args.skip_benchmark:
        bench_results = run_benchmark(
            size=size,
            t_max=t_max,
            k_threshold=k_threshold,
            snapshots=snapshots,
        )
        markdown_table = format_timing_markdown(bench_results)
        timing_path = figures_dir / "timing_table.md"
        timing_path.write_text(markdown_table, encoding="utf-8")
        print()
        print(markdown_table, end="")
        print(f"\nSaved timing table to {timing_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
