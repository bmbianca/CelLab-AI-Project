"""citirea setului de date pentru clasificarea binara (label = steps_left <= 20)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

# acest fisier citeste samples.npz si labels.csv si intoarce un split gata de antrenare.

_VALID_SPLITS = {"train", "val", "test"}
_REQUIRED_COLUMNS = {"sample_id", "density", "label", "split"}


# citeste un split si intoarce imaginile, eticheta 0/1 si densitatea initiala.
def load_split(
    data_dir: str | Path, split: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """intoarce X (float32, (n, 1, 16, 16)), y (int64, 0/1) si density (float32)."""
    if split not in _VALID_SPLITS:
        raise ValueError(f"split must be one of {sorted(_VALID_SPLITS)}, got {split!r}")

    data_path = Path(data_dir)
    with np.load(data_path / "samples.npz", allow_pickle=False) as archive:
        if "X" not in archive:
            raise ValueError(f"{data_path / 'samples.npz'} does not contain key 'X'")
        samples = archive["X"]

    if samples.ndim != 3 or samples.shape[1:] != (16, 16):
        raise ValueError(f"Expected samples with shape (n, 16, 16), got {samples.shape}")

    images: list[np.ndarray] = []
    labels: list[int] = []
    densities: list[float] = []
    seen_ids: set[int] = set()

    with (data_path / "labels.csv").open(newline="", encoding="utf-8") as labels_file:
        reader = csv.DictReader(labels_file)
        missing_columns = _REQUIRED_COLUMNS - set(reader.fieldnames or ())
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
                raise ValueError(f"Duplicate sample_id {sample_id} in split {split!r}")

            label = int(row["label"])
            if label not in (0, 1):
                raise ValueError(f"label must be 0 or 1 for sample_id {sample_id}")
            density = float(samples[sample_id].mean())
            if not np.isfinite(density):
                raise ValueError(f"Non-finite density for sample_id {sample_id}")

            seen_ids.add(sample_id)
            images.append(samples[sample_id])
            labels.append(label)
            densities.append(density)

    if not images:
        raise ValueError(f"No samples found for split {split!r} in {data_path}")

    x = np.asarray(images, dtype=np.float32)[:, np.newaxis, :, :]
    y = np.asarray(labels, dtype=np.int64)
    density_array = np.asarray(densities, dtype=np.float32)
    return x, y, density_array
