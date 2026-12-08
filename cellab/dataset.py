"""
CelLab – Dataset generation for Game of Life attractor prediction.

Generates trajectory snapshots and trajectory-level metadata for binary
classification (``steps_left <= K``) and regression (``steps_left``),
guaranteeing trajectory-level train/val/test splits with zero leakage and
exact seed-based reproducibility.
"""

from __future__ import annotations

import csv
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from cellab.analysis import first_repeat
from cellab.library import load_automaton
from cellab.world import random_world

__all__ = [
    "LABELS_COLUMNS",
    "TRAJECTORIES_COLUMNS",
    "generate_dataset",
]

LABELS_COLUMNS = [
    "sample_id",
    "traj_id",
    "density",
    "t",
    "t_enter",
    "period",
    "steps_left",
    "label",
    "split",
]

TRAJECTORIES_COLUMNS = [
    "traj_id",
    "seed",
    "density",
    "t_enter",
    "period",
    "alive_final",
]

_AUTOMATON_NAME = "game_of_life"
_MIN_INIT_DENSITY = 0.15
_MAX_INIT_DENSITY = 0.50
_TRAIN_RATIO = 0.70
_VAL_RATIO = 0.15


def _validate_int_param(name: str, value: int, *, min_value: int) -> int:
    """Validate that *value* is a non-boolean integer >= *min_value*."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < min_value:
        raise ValueError(f"{name} must be an integer >= {min_value}, got {value!r}.")
    return int(value)


def _assign_trajectory_splits(
    traj_ids: list[int],
    seed: int,
) -> dict[int, str]:
    """Deterministically shuffle *traj_ids* and split 70% / 15% / 15%."""
    count = len(traj_ids)
    if count == 0:
        return {}

    split_rng = np.random.default_rng(seed)
    shuffled = np.array(traj_ids, dtype=np.int64)
    split_rng.shuffle(shuffled)

    if count < 3:
        splits = ("train", "val", "test")
        return {int(tid): splits[idx] for idx, tid in enumerate(shuffled)}

    n_train = max(1, int(_TRAIN_RATIO * count))
    n_val = max(1, int(_VAL_RATIO * count))
    if n_train + n_val >= count:
        n_train = max(1, count - n_val - 1)
    if n_train + n_val >= count:
        n_val = max(1, count - n_train - 1)

    split_by_traj: dict[int, str] = {}
    for tid in shuffled[:n_train]:
        split_by_traj[int(tid)] = "train"
    for tid in shuffled[n_train : n_train + n_val]:
        split_by_traj[int(tid)] = "val"
    for tid in shuffled[n_train + n_val :]:
        split_by_traj[int(tid)] = "test"
    return split_by_traj


def generate_dataset(
    *,
    n: int = 10000,
    size: int = 16,
    t_max: int = 1000,
    k: int = 20,
    snapshots: int = 4,
    seed: int = 0,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Generate a reproducible Game of Life trajectory dataset.

    Parameters
    ----------
    n : int, optional
        Number of trajectories to attempt (``traj_id`` in ``0 .. n - 1``).
    size : int, optional
        Grid width and height (``(size, size)``).
    t_max : int, optional
        Maximum number of simulation steps passed to :func:`first_repeat`.
    k : int, optional
        Classification horizon: ``label = 1 if steps_left <= k else 0``.
    snapshots : int, optional
        Maximum number of distinct generations sampled in ``0 .. t_enter``
        per trajectory.
    seed : int, optional
        Master seed for deterministic density sampling, snapshot selection,
        per-trajectory seeds (``seed + traj_id``), and split shuffling.
    out_dir : str | Path
        Destination directory where ``samples.npz``, ``labels.csv``,
        ``trajectories.csv``, and ``meta.json`` are written.

    Returns
    -------
    dict[str, Any]
        Metadata dictionary matching the contents written to ``meta.json``.
    """
    n_trajectories = _validate_int_param("n", n, min_value=1)
    grid_size = _validate_int_param("size", size, min_value=1)
    max_steps = _validate_int_param("t_max", t_max, min_value=0)
    horizon_k = _validate_int_param("k", k, min_value=0)
    num_snapshots = _validate_int_param("snapshots", snapshots, min_value=1)
    master_seed = _validate_int_param("seed", seed, min_value=0)

    t_start = time.perf_counter()

    automaton = load_automaton(_AUTOMATON_NAME)
    dead_idx = automaton.states.index("DEAD")
    alive_idx = automaton.states.index("ALIVE")

    master_rng = np.random.default_rng(master_seed)

    trajectory_rows: list[dict[str, Any]] = []
    pending_samples: list[tuple[np.ndarray, dict[str, Any]]] = []
    skipped_trajectories = 0

    for traj_id in range(n_trajectories):
        init_density = float(master_rng.uniform(_MIN_INIT_DENSITY, _MAX_INIT_DENSITY))
        traj_seed = master_seed + traj_id

        init_world = random_world(
            (grid_size, grid_size),
            automaton,
            {"ALIVE": init_density},
            traj_seed,
        )
        traj_rng = np.random.default_rng(traj_seed)
        t_enter, period, generations = first_repeat(
            init_world,
            automaton,
            max_steps,
            traj_rng,
        )

        if t_enter is None or period is None:
            skipped_trajectories += 1
            continue

        alive_final = int(np.count_nonzero(generations[t_enter] == alive_idx))
        trajectory_rows.append(
            {
                "traj_id": traj_id,
                "seed": traj_seed,
                "density": init_density,
                "t_enter": int(t_enter),
                "period": int(period),
                "alive_final": alive_final,
            }
        )

        sample_count = min(num_snapshots, t_enter + 1)
        chosen_generations = sorted(
            int(gen)
            for gen in master_rng.choice(
                t_enter + 1,
                size=sample_count,
                replace=False,
            )
        )

        for t in chosen_generations:
            grid = generations[t]
            # Explicit state mapping: 0 = DEAD, 1 = ALIVE.
            binary_grid = np.where(grid == alive_idx, 1, 0).astype(np.uint8)
            if np.any((grid != dead_idx) & (grid != alive_idx)):
                raise ValueError("Unexpected state index encountered in grid.")

            steps_left = int(t_enter - t)
            label = 1 if steps_left <= horizon_k else 0
            snapshot_density = float(binary_grid.mean())

            pending_samples.append(
                (
                    binary_grid,
                    {
                        "traj_id": traj_id,
                        "density": snapshot_density,
                        "t": t,
                        "t_enter": int(t_enter),
                        "period": int(period),
                        "steps_left": steps_left,
                        "label": label,
                    },
                )
            )

    kept_traj_ids = [row["traj_id"] for row in trajectory_rows]
    split_by_traj = _assign_trajectory_splits(kept_traj_ids, master_seed)

    split_counts = {"train": 0, "val": 0, "test": 0}
    split_trajectory_counts = {"train": 0, "val": 0, "test": 0}
    for tid in kept_traj_ids:
        split_trajectory_counts[split_by_traj[tid]] += 1

    label_rows: list[dict[str, Any]] = []
    grids: list[np.ndarray] = []
    positive_count = 0

    for sample_id, (binary_grid, record) in enumerate(pending_samples):
        split = split_by_traj[record["traj_id"]]
        split_counts[split] += 1
        positive_count += record["label"]
        grids.append(binary_grid)
        label_rows.append(
            {
                "sample_id": sample_id,
                "traj_id": record["traj_id"],
                "density": record["density"],
                "t": record["t"],
                "t_enter": record["t_enter"],
                "period": record["period"],
                "steps_left": record["steps_left"],
                "label": record["label"],
                "split": split,
            }
        )

    if grids:
        x_array = np.stack(grids, axis=0).astype(np.uint8)
    else:
        x_array = np.empty((0, grid_size, grid_size), dtype=np.uint8)

    output_path = Path(out_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(output_path / "samples.npz", X=x_array)

    with (output_path / "labels.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=LABELS_COLUMNS)
        writer.writeheader()
        writer.writerows(label_rows)

    with (output_path / "trajectories.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=TRAJECTORIES_COLUMNS)
        writer.writeheader()
        writer.writerows(trajectory_rows)

    generation_time_s = time.perf_counter() - t_start
    num_samples = len(label_rows)
    num_trajectories = len(trajectory_rows)
    positive_ratio = float(positive_count / num_samples) if num_samples > 0 else 0.0
    ms_per_trajectory = (generation_time_s * 1000.0) / n_trajectories

    meta: dict[str, Any] = {
        "automaton": _AUTOMATON_NAME,
        "size": grid_size,
        "K": horizon_k,
        "T_max": max_steps,
        "snapshots": num_snapshots,
        "num_trajectories": num_trajectories,
        "skipped_trajectories": skipped_trajectories,
        "num_samples": num_samples,
        "positive_ratio": positive_ratio,
        "split_counts": split_counts,
        "split_trajectory_counts": split_trajectory_counts,
        "seed": master_seed,
        "generation_time_s": generation_time_s,
        "ms_per_trajectory": ms_per_trajectory,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "date": datetime.now(timezone.utc).astimezone().isoformat(),
    }

    with (output_path / "meta.json").open("w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
        fh.write("\n")

    return meta
