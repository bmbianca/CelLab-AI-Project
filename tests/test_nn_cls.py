from __future__ import annotations

import csv
import subprocess
import sys

import numpy as np
import pytest
import torch

from cellab.nn_cls.baselines import fit_baselines, predict_baselines
from cellab.nn_cls.data import load_split
from cellab.nn_cls.evaluate import scores
from cellab.nn_cls.model import CNNClassifier
from cellab.nn_cls.train import train_model

# acest fisier verifica loaderul, CNN-ul, baseline-urile, metricile si antrenarea (clasificare).

_FIELDNAMES = (
    "sample_id", "traj_id", "density", "t", "t_enter",
    "period", "steps_left", "label", "split",
)


# creeaza un folder fals: 40 de grile aleatoare + labels.csv in formatul din sectiunea 3.
def _write_fake_dataset(data_dir):
    data_dir.mkdir()
    samples = np.random.default_rng(7).integers(0, 2, size=(40, 16, 16), dtype=np.uint8)
    np.savez_compressed(data_dir / "samples.npz", X=samples)
    with (data_dir / "labels.csv").open("w", newline="", encoding="utf-8") as labels_file:
        writer = csv.DictWriter(labels_file, fieldnames=_FIELDNAMES)
        writer.writeheader()
        for sample_id in range(40):
            steps_left = (sample_id * 7) % 50
            split = "train" if sample_id < 24 else "val" if sample_id < 32 else "test"
            writer.writerow(
                {
                    "sample_id": sample_id,
                    "traj_id": sample_id // 4,
                    "density": 0.15 + sample_id / 100,
                    "t": 0,
                    "t_enter": steps_left,
                    "period": 1,
                    "steps_left": steps_left,
                    "label": int(steps_left <= 20),
                    "split": split,
                }
            )
    return samples


# B1: forma (n, 1, 16, 16) float32, etichete 0/1 si ordinea din labels.csv.
def test_load_split_returns_images_and_binary_labels(tmp_path):
    samples = _write_fake_dataset(tmp_path / "fake")

    x, y, density = load_split(tmp_path / "fake", "train")

    assert x.shape == (24, 1, 16, 16)
    assert x.dtype == np.float32
    assert y.dtype == np.int64
    assert density.dtype == np.float32
    assert set(np.unique(y)) <= {0, 1}
    np.testing.assert_array_equal(x[:, 0], samples[:24])
    expected = np.array([int((i * 7) % 50 <= 20) for i in range(24)])
    np.testing.assert_array_equal(y, expected)
    assert len(load_split(tmp_path / "fake", "val")[0]) == 8
    assert len(load_split(tmp_path / "fake", "test")[0]) == 8


# B1: split necunoscut, split gol sau eticheta invalida dau ValueError.
def test_load_split_rejects_bad_split_and_bad_labels(tmp_path):
    data_dir = tmp_path / "fake"
    _write_fake_dataset(data_dir)

    with pytest.raises(ValueError, match="split must be"):
        load_split(data_dir, "validation")

    labels_path = data_dir / "labels.csv"
    with labels_path.open(newline="", encoding="utf-8") as labels_file:
        rows = list(csv.DictReader(labels_file))

    def rewrite(new_rows):
        with labels_path.open("w", newline="", encoding="utf-8") as labels_file:
            writer = csv.DictWriter(labels_file, fieldnames=_FIELDNAMES)
            writer.writeheader()
            writer.writerows(new_rows)

    rewrite([row for row in rows if row["split"] != "test"])
    with pytest.raises(ValueError, match="No samples"):
        load_split(data_dir, "test")

    rows[0]["label"] = "2"
    rewrite(rows)
    with pytest.raises(ValueError, match="label must be 0 or 1"):
        load_split(data_dir, "train")


# B2: un logit pe exemplu, forma (batch,), si aceeasi iesire dupa torch.roll in eval.
def test_cnn_outputs_one_logit_and_is_roll_invariant_in_eval():
    torch.manual_seed(0)
    model = CNNClassifier(channels=4).eval()
    x = torch.randint(0, 2, (3, 1, 16, 16)).float()

    with torch.inference_mode():
        original = model(x)
        translated = model(torch.roll(x, shifts=(5, -3), dims=(2, 3)))

    assert original.shape == (3,)
    torch.testing.assert_close(original, translated, atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError):
        CNNClassifier(channels=0)


# B3: cele 4 baseline-uri si valorile metricilor pe un caz calculat de mana.
def test_baselines_and_scores():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 2, size=(20, 1, 16, 16)).astype(np.float32)
    y = np.array([0] * 14 + [1] * 6)
    density = np.linspace(0.15, 0.5, 20).astype(np.float32)

    models = fit_baselines(x, y, density, seed=0)
    predictions = predict_baselines(models, x[:5], density[:5])

    assert set(predictions) == {
        "baseline_0_majority",
        "baseline_1_random",
        "baseline_2_density_logreg",
        "baseline_3_pixel_logreg",
    }
    np.testing.assert_array_equal(predictions["baseline_0_majority"], np.zeros(5))
    assert all(set(np.unique(p)) <= {0, 1} for p in predictions.values())

    # y_true = [1, 1, 0, 0], y_pred = [1, 0, 0, 1]: P = R = F1 = 0.5, macro-F1 = 0.5
    result = scores(np.array([1, 1, 0, 0]), np.array([1, 0, 0, 1]))
    assert result == pytest.approx(
        {"accuracy": 0.5, "precision": 0.5, "recall": 0.5, "f1": 0.5, "macro_f1": 0.5}
    )
    # clasa majoritara pe date dezechilibrate: acuratete mare, dar macro-F1 mic
    majority = scores(np.array([0, 0, 0, 1]), np.zeros(4, dtype=int))
    assert majority["accuracy"] == 0.75
    assert majority["f1"] == 0.0
    assert majority["macro_f1"] == pytest.approx((6 / 7) / 2)
    with pytest.raises(ValueError):
        scores(np.array([0, 2]), np.array([0, 1]))


# B4: antrenarea scrie best.pt, config.json, history.csv; evaluate.py merge pe checkpoint.
def test_training_saves_checkpoint_history_and_evaluates(tmp_path):
    data_dir = tmp_path / "fake"
    _write_fake_dataset(data_dir)
    output_dir = tmp_path / "run"

    result = train_model(
        data_dir, output_dir, channels=4, epochs=3, patience=2,
        batch_size=8, seed=1, augment=True,
    )

    assert 1 <= result["best_epoch"] <= 3
    assert 0.0 <= result["best_val_macro_f1"] <= 1.0
    assert (output_dir / "best.pt").is_file()
    assert (output_dir / "config.json").is_file()
    with (output_dir / "history.csv").open(encoding="utf-8") as history_file:
        rows = list(csv.DictReader(history_file))
    assert 1 <= len(rows) <= 3
    assert list(rows[0]) == ["epoch", "train_loss", "val_loss", "val_acc", "val_macro_f1"]

    evaluation_dir = tmp_path / "evaluation"
    completed = subprocess.run(
        [
            sys.executable, "-m", "cellab.nn_cls.evaluate",
            "--data", str(data_dir), "--split", "val",
            "--checkpoint", str(output_dir / "best.pt"),
            "--out", str(evaluation_dir),
        ],
        check=True, capture_output=True, text=True,
    )
    assert "Split: val" in completed.stdout
    assert "baseline_3_pixel_logreg" in completed.stdout
    assert (evaluation_dir / "metrics.csv").is_file()
    assert (evaluation_dir / "confusion_matrix.png").is_file()
    assert (evaluation_dir / "training_curves.png").is_file()
