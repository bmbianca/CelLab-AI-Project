"""functii pentru citirea datelor folosite la prezicerea numarului de generatii."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

# acest fisier citeste imaginile si etichetele si le pregateste pentru model.

_VALID_SPLITS = {"train", "val", "test"}
_REQUIRED_COLUMNS = {"sample_id", "density", "steps_left", "split"}


# citeste un split si transforma steps_left in tinta logaritmica folosita la antrenare.
def load_split(
    data_dir: str | Path, split: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """incarca imaginile, tinta logaritmica si densitatea pentru un split."""
    if split not in _VALID_SPLITS:
        raise ValueError(f"split must be one of {sorted(_VALID_SPLITS)}, got {split!r}")

    data_path = Path(data_dir)
    with np.load(data_path / "samples.npz", allow_pickle=False) as archive:
        if "X" not in archive:
            raise ValueError(f"{data_path / 'samples.npz'} does not contain key 'X'")
        samples = archive["X"]

    if samples.ndim != 3 or samples.shape[1:] != (16, 16):
        raise ValueError(
            f"Expected samples with shape (n, 16, 16), got {samples.shape}"
        )

    images: list[np.ndarray] = []
    targets: list[float] = []
    densities: list[float] = []
    seen_ids: set[int] = set()

    with (data_path / "labels.csv").open(
        newline="", encoding="utf-8"
    ) as labels_file:
        reader = csv.DictReader(labels_file)
        columns = set(reader.fieldnames or ())
        missing_columns = _REQUIRED_COLUMNS - columns
        if missing_columns:
            raise ValueError(
                f"labels.csv is missing required columns: {sorted(missing_columns)}"
            )

        for row in reader:
            if row["split"] != split:
                continue

            sample_id = int(row["sample_id"])
            if sample_id < 0 or sample_id >= len(samples):
                raise ValueError(
                    f"sample_id {sample_id} is outside samples.npz "
                    f"(0 <= id < {len(samples)})"
                )
            if sample_id in seen_ids:
                raise ValueError(
                    f"Duplicate sample_id {sample_id} in split {split!r}"
                )

            density = float(np.asarray(samples[sample_id], dtype=np.float32).mean())
            steps_left = int(row["steps_left"])
            if not np.isfinite(density):
                raise ValueError(f"Non-finite density for sample_id {sample_id}")
            if steps_left < 0:
                raise ValueError(
                    f"steps_left must be non-negative for sample_id {sample_id}"
                )

            seen_ids.add(sample_id)
            images.append(samples[sample_id])
            targets.append(float(np.log1p(steps_left)))
            densities.append(density)

    if not images:
        raise ValueError(f"No samples found for split {split!r} in {data_path}")

    x = np.asarray(images, dtype=np.float32)[:, np.newaxis, :, :]
    y = np.asarray(targets, dtype=np.float32)
    density_array = np.asarray(densities, dtype=np.float32)
    return x, y, density_array
