from __future__ import annotations

import csv
import subprocess
import sys

import numpy as np
import pytest
import torch

from cellab.nn_reg.baselines import fit_baselines, predict_baselines
from cellab.nn_reg.data import load_split
from cellab.nn_reg.evaluate import scores
from cellab.nn_reg.model import CNNRegressor
from cellab.nn_reg.train import train_model

# acest fisier verifica citirea datelor, reteaua, baseline-urile si antrenarea.

# creeaza un set mic de date temporar pentru testele care au nevoie de fisiere.
def _write_fake_dataset(data_dir):
    data_dir.mkdir()
    samples = np.random.default_rng(4).integers(
        0, 2, size=(40, 16, 16), dtype=np.uint8
    )
    np.savez_compressed(data_dir / "samples.npz", X=samples)
    with (data_dir / "labels.csv").open(
        "w", newline="", encoding="utf-8"
    ) as labels_file:
        writer = csv.DictWriter(
            labels_file,
            fieldnames=(
                "sample_id",
                "traj_id",
                "density",
                "t",
                "t_enter",
                "period",
                "steps_left",
                "label",
                "split",
            ),
        )
        writer.writeheader()
        for sample_id in range(40):
            split = "train" if sample_id < 24 else "val" if sample_id < 32 else "test"
            writer.writerow(
                {
                    "sample_id": sample_id,
                    "traj_id": sample_id // 4,
                    "density": 0.15 + sample_id / 100,
                    "t": 0,
                    "t_enter": sample_id % 8,
                    "period": 1,
                    "steps_left": sample_id % 8,
                    "label": int(sample_id % 8 <= 20),
                    "split": split,
                }
            )
    return samples


# verifica forma, tipurile si valorile returnate de loader.
def test_load_split_returns_images_log_targets_and_density(tmp_path):
    samples = _write_fake_dataset(tmp_path / "fake")

    x, y, density = load_split(tmp_path / "fake", "train")

    assert x.shape == (24, 1, 16, 16)
    assert x.dtype == np.float32
    assert y.dtype == np.float32
    assert density.dtype == np.float32
    np.testing.assert_array_equal(x[:, 0], samples[:24])
    np.testing.assert_allclose(y[:8], np.log1p(np.arange(8)))
    expected_density = samples[:24].astype(np.float32).mean(axis=(1, 2))
    np.testing.assert_allclose(density, expected_density)


# verifica raspunsurile loaderului pentru un split gresit sau fara exemple.
def test_load_split_rejects_unknown_or_empty_split(tmp_path):
    data_dir = tmp_path / "fake"
    _write_fake_dataset(data_dir)

    with pytest.raises(ValueError, match="split must be"):
        load_split(data_dir, "validation")

    labels_path = data_dir / "labels.csv"
    with labels_path.open(newline="", encoding="utf-8") as labels_file:
        rows = list(csv.DictReader(labels_file))
        fieldnames = rows[0].keys()
    with labels_path.open("w", newline="", encoding="utf-8") as labels_file:
        writer = csv.DictWriter(labels_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(row for row in rows if row["split"] != "test")
    with pytest.raises(ValueError, match="No samples"):
        load_split(data_dir, "test")


# verifica forma predictiei si stabilitatea la mutarea circulara a grilei.
def test_cnn_outputs_one_value_and_is_roll_invariant_in_eval():
    model = CNNRegressor(channels=4).eval()
    x = torch.rand(3, 1, 16, 16)

    with torch.inference_mode():
        original = model(x)
        translated = model(torch.roll(x, shifts=(5, -3), dims=(2, 3)))

    assert original.shape == (3,)
    torch.testing.assert_close(original, translated, atol=1e-6, rtol=1e-6)


# verifica modelele de referinta si valorile metricilor calculate.
def test_baselines_and_scores_return_expected_regression_metrics():
    x = np.zeros((4, 1, 16, 16), dtype=np.float32)
    y = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32)
    density = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    models = fit_baselines(x, y, density)
    predictions = predict_baselines(models, x[:2], density[:2])

    assert set(predictions) == {
        "baseline_0_mean",
        "baseline_1_density_linear",
        "baseline_2_pixel_ridge",
    }
    assert scores(np.array([0.0, 1.0]), np.array([0.0, 1.0])) == {
        "mse": 0.0,
        "mae": 0.0,
        "r2": 1.0,
        "mae_generations": 0.0,
    }
    with pytest.raises(ValueError, match="overflow"):
        scores(np.array([0.0]), np.array([1000.0]))


# verifica salvarea checkpointului, a istoricului si evaluarea de test.
def test_training_saves_best_checkpoint_and_history(tmp_path):
    data_dir = tmp_path / "fake"
    _write_fake_dataset(data_dir)
    output_dir = tmp_path / "run"

    result = train_model(
        data_dir,
        output_dir,
        channels=4,
        epochs=2,
        patience=2,
        batch_size=8,
        seed=3,
        augment=True,
    )

    assert 1 <= result["best_epoch"] <= 2
    assert (output_dir / "best.pt").is_file()
    assert (output_dir / "config.json").is_file()
    with (output_dir / "history.csv").open(encoding="utf-8") as history_file:
        rows = list(csv.DictReader(history_file))
    assert 1 <= len(rows) <= 2
    assert set(rows[0]) == {"epoch", "train_loss", "val_loss", "val_mae"}

    evaluation_dir = tmp_path / "evaluation"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "cellab.nn_reg.evaluate",
            "--data",
            str(data_dir),
            "--split",
            "test",
            "--checkpoint",
            str(output_dir / "best.pt"),
            "--out",
            str(evaluation_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Split: test" in completed.stdout
    assert (evaluation_dir / "metrics.csv").is_file()
    assert (evaluation_dir / "prediction_vs_truth.png").is_file()
    assert (evaluation_dir / "training_curves.png").is_file()
