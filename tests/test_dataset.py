import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cellab.dataset import (
    LABELS_COLUMNS,
    TRAJECTORIES_COLUMNS,
    generate_dataset,
)


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    return fieldnames, rows


@pytest.fixture
def mini_dataset(tmp_path: Path) -> Path:
    out_dir = tmp_path / "ds_n30"
    generate_dataset(
        n=30,
        size=16,
        t_max=1000,
        k=20,
        snapshots=4,
        seed=0,
        out_dir=out_dir,
    )
    return out_dir


def test_samples_npz_format(mini_dataset: Path):
    with np.load(mini_dataset / "samples.npz", allow_pickle=False) as archive:
        assert "X" in archive
        x = archive["X"]

    assert x.dtype == np.uint8
    assert x.ndim == 3
    assert x.shape[0] > 0
    assert x.shape[1:] == (16, 16)
    assert set(np.unique(x).tolist()).issubset({0, 1})


def test_labels_csv_columns_and_integrity(mini_dataset: Path):
    with np.load(mini_dataset / "samples.npz", allow_pickle=False) as archive:
        x = archive["X"]
    n_samples = x.shape[0]

    columns, rows = _read_csv(mini_dataset / "labels.csv")
    assert columns == [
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
    assert columns == LABELS_COLUMNS
    assert len(rows) == n_samples

    for idx, row in enumerate(rows):
        assert int(row["sample_id"]) == idx
        t = int(row["t"])
        t_enter = int(row["t_enter"])
        period = int(row["period"])
        steps_left = int(row["steps_left"])
        label = int(row["label"])
        density = float(row["density"])

        assert 0 <= t <= t_enter
        assert period >= 1
        assert steps_left == t_enter - t
        assert label == (1 if steps_left <= 20 else 0)
        assert np.isfinite(density)
        assert density == pytest.approx(float(x[idx].mean()))
        assert row["split"] in {"train", "val", "test"}


def test_trajectories_csv_columns_and_values(mini_dataset: Path):
    columns, traj_rows = _read_csv(mini_dataset / "trajectories.csv")
    assert columns == [
        "traj_id",
        "seed",
        "density",
        "t_enter",
        "period",
        "alive_final",
    ]
    assert columns == TRAJECTORIES_COLUMNS
    assert len(traj_rows) > 0

    for row in traj_rows:
        traj_id = int(row["traj_id"])
        traj_seed = int(row["seed"])
        init_density = float(row["density"])
        t_enter = int(row["t_enter"])
        period = int(row["period"])
        alive_final = int(row["alive_final"])

        assert traj_seed == 0 + traj_id
        assert 0.15 <= init_density <= 0.50
        assert t_enter >= 0
        assert period >= 1
        assert 0 <= alive_final <= 16 * 16


def test_zero_leakage_across_splits(mini_dataset: Path):
    _, rows = _read_csv(mini_dataset / "labels.csv")

    split_to_trajs: dict[str, set[int]] = {"train": set(), "val": set(), "test": set()}
    traj_splits: dict[int, set[str]] = {}

    for row in rows:
        tid = int(row["traj_id"])
        split = row["split"]
        split_to_trajs[split].add(tid)
        traj_splits.setdefault(tid, set()).add(split)

    assert len(split_to_trajs["train"]) > 0
    assert len(split_to_trajs["val"]) > 0
    assert len(split_to_trajs["test"]) > 0
    assert split_to_trajs["train"].isdisjoint(split_to_trajs["val"])
    assert split_to_trajs["train"].isdisjoint(split_to_trajs["test"])
    assert split_to_trajs["val"].isdisjoint(split_to_trajs["test"])
    assert all(len(splits) == 1 for splits in traj_splits.values())


def test_meta_json_contains_required_fields(mini_dataset: Path):
    meta = json.loads((mini_dataset / "meta.json").read_text(encoding="utf-8"))
    with np.load(mini_dataset / "samples.npz", allow_pickle=False) as archive:
        n_samples = int(archive["X"].shape[0])

    required_keys = {
        "automaton",
        "size",
        "K",
        "T_max",
        "snapshots",
        "num_trajectories",
        "num_samples",
        "positive_ratio",
        "split_counts",
        "seed",
        "generation_time_s",
        "ms_per_trajectory",
        "python_version",
        "numpy_version",
        "date",
    }
    assert required_keys.issubset(meta.keys())
    assert meta["automaton"] == "game_of_life"
    assert meta["size"] == 16
    assert meta["K"] == 20
    assert meta["T_max"] == 1000
    assert meta["snapshots"] == 4
    assert meta["num_samples"] == n_samples
    assert sum(meta["split_counts"].values()) == n_samples
    assert 0.0 <= meta["positive_ratio"] <= 1.0
    assert meta["seed"] == 0
    assert meta["generation_time_s"] >= 0.0
    assert meta["ms_per_trajectory"] >= 0.0


def test_exact_reproducibility_via_cli(tmp_path: Path):
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "generate_dataset.py"

    for out_dir in (out_a, out_b):
        result = subprocess.run(
            [
                sys.executable,
                str(script_path),
                "--n",
                "30",
                "--size",
                "16",
                "--tmax",
                "1000",
                "--k",
                "20",
                "--snapshots",
                "4",
                "--seed",
                "0",
                "--out",
                str(out_dir),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "Generated" in result.stdout

    with (
        np.load(out_a / "samples.npz", allow_pickle=False) as arch_a,
        np.load(out_b / "samples.npz", allow_pickle=False) as arch_b,
    ):
        assert np.array_equal(arch_a["X"], arch_b["X"])

    _, rows_a = _read_csv(out_a / "labels.csv")
    _, rows_b = _read_csv(out_b / "labels.csv")
    assert rows_a == rows_b

    _, traj_a = _read_csv(out_a / "trajectories.csv")
    _, traj_b = _read_csv(out_b / "trajectories.csv")
    assert traj_a == traj_b


def test_non_repeating_trajectories_are_skipped_cleanly(tmp_path: Path):
    out_dir = tmp_path / "short_tmax"
    meta = generate_dataset(
        n=15,
        size=16,
        t_max=1,
        k=20,
        snapshots=4,
        seed=7,
        out_dir=out_dir,
    )
    assert meta["skipped_trajectories"] > 0
    _, rows = _read_csv(out_dir / "labels.csv")
    for row in rows:
        assert row["t_enter"] not in ("", "None", "nan", "NaN")
        assert row["period"] not in ("", "None", "nan", "NaN")
        assert row["steps_left"] not in ("", "None", "nan", "NaN")
