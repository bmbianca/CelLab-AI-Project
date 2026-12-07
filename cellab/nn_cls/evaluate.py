"""metrici si evaluare pentru experimentul de clasificare."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from cellab.nn_cls.baselines import fit_baselines, predict_baselines
from cellab.nn_cls.data import load_split
from cellab.nn_cls.model import CNNClassifier

# acest fisier calculeaza metricile, compara CNN-ul cu baseline-urile si salveaza figurile.

METRIC_NAMES = ("accuracy", "precision", "recall", "f1", "macro_f1")


# acuratete, precizie, recall, F1 pe clasa pozitiva si macro-F1 (metrica principala).
def scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """intoarce metricile de clasificare pentru etichete 0/1."""
    true_labels = np.asarray(y_true).reshape(-1)
    predicted_labels = np.asarray(y_pred).reshape(-1)
    if len(true_labels) == 0:
        raise ValueError("y_true and y_pred must contain at least one value")
    if len(true_labels) != len(predicted_labels):
        raise ValueError("y_true and y_pred must have equal lengths")
    if not np.isin(true_labels, (0, 1)).all() or not np.isin(predicted_labels, (0, 1)).all():
        raise ValueError("y_true and y_pred must contain only 0/1 labels")

    return {
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "precision": float(
            precision_score(true_labels, predicted_labels, zero_division=0)
        ),
        "recall": float(recall_score(true_labels, predicted_labels, zero_division=0)),
        "f1": float(f1_score(true_labels, predicted_labels, zero_division=0)),
        "macro_f1": float(
            f1_score(
                true_labels,
                predicted_labels,
                average="macro",
                labels=[0, 1],
                zero_division=0,
            )
        ),
    }


# aplica reteaua pe loturi si intoarce logiturile pentru tot splitul.
def predict_logits(model: CNNClassifier, x: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """intoarce logiturile modelului (in modul eval) pentru imaginile primite."""
    model.eval()
    outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(np.ascontiguousarray(x[start : start + batch_size]))
            outputs.append(model(batch).cpu().numpy())
    return np.concatenate(outputs).astype(np.float32, copy=False)


# incarca un checkpoint best.pt salvat de train.py.
def load_checkpoint(checkpoint_path: str | Path) -> CNNClassifier:
    """reconstruieste CNN-ul din best.pt (cu numarul de canale din config)."""
    checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    model = CNNClassifier(channels=int(checkpoint["config"]["channels"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval()


# scrie metrics.csv, matricea de confuzie a CNN-ului si curbele de antrenare.
def _write_outputs(
    output_dir: Path,
    results: dict[str, dict[str, float]],
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    history_path: Path | None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as metrics_file:
        writer = csv.DictWriter(metrics_file, fieldnames=("model", *METRIC_NAMES))
        writer.writeheader()
        for model_name, metric_values in results.items():
            writer.writerow({"model": model_name, **metric_values})

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if "cnn" in predictions:
        matrix = confusion_matrix(y_true, predictions["cnn"], labels=[0, 1])
        np.savetxt(output_dir / "confusion_matrix.csv", matrix, fmt="%d", delimiter=",")
        figure, axis = plt.subplots(figsize=(4, 4))
        axis.imshow(matrix, cmap="Blues")
        for row in range(2):
            for column in range(2):
                value = matrix[row, column]
                color = "white" if value > matrix.max() / 2 else "black"
                axis.text(column, row, str(value), ha="center", va="center", color=color)
        axis.set_xticks([0, 1], ["> 20 (0)", "≤ 20 (1)"])
        axis.set_yticks([0, 1], ["> 20 (0)", "≤ 20 (1)"])
        axis.set(xlabel="Prezis", ylabel="Real", title="Matrice de confuzie CNN")
        figure.tight_layout()
        figure.savefig(output_dir / "confusion_matrix.png", dpi=150)
        plt.close(figure)

    if history_path is not None and history_path.exists():
        history = np.genfromtxt(history_path, delimiter=",", names=True)
        if history.size:
            history = np.atleast_1d(history)
            figure, (loss_axis, f1_axis) = plt.subplots(1, 2, figsize=(9, 3.5))
            loss_axis.plot(history["epoch"], history["train_loss"], label="train loss")
            loss_axis.plot(history["epoch"], history["val_loss"], label="val loss")
            loss_axis.set(xlabel="Epocă", ylabel="BCE")
            loss_axis.legend()
            f1_axis.plot(history["epoch"], history["val_macro_f1"], label="val macro-F1")
            f1_axis.plot(history["epoch"], history["val_acc"], label="val acuratețe")
            f1_axis.set(xlabel="Epocă", ylabel="Scor")
            f1_axis.legend()
            figure.tight_layout()
            figure.savefig(output_dir / "training_curves.png", dpi=150)
            plt.close(figure)


# argumentele din terminal: baseline-uri mereu, CNN doar daca se da --checkpoint.
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate classification baselines and an optional CNN checkpoint."
    )
    parser.add_argument("--data", required=True, help="Dataset folder")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--checkpoint", help="Path to best.pt; omit for baselines only")
    parser.add_argument("--out", help="Directory for metrics.csv and figures")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the random baseline")
    args = parser.parse_args()

    x_train, y_train, density_train = load_split(args.data, "train")
    x_eval, y_eval, density_eval = load_split(args.data, args.split)
    baseline_models = fit_baselines(x_train, y_train, density_train, seed=args.seed)
    predictions = predict_baselines(baseline_models, x_eval, density_eval)

    history_path: Path | None = None
    if args.checkpoint:
        model = load_checkpoint(args.checkpoint)
        predictions["cnn"] = (predict_logits(model, x_eval) > 0).astype(np.int64)
        history_path = Path(args.checkpoint).parent / "history.csv"

    results = {name: scores(y_eval, prediction) for name, prediction in predictions.items()}

    print(f"Split: {args.split} (n={len(y_eval)}, pozitive={y_eval.mean():.1%})")
    print(f"{'Model':28} {'Acc':>8} {'Prec':>8} {'Recall':>8} {'F1':>8} {'Macro-F1':>9}")
    for name, values in results.items():
        print(
            f"{name:28} {values['accuracy']:8.4f} {values['precision']:8.4f} "
            f"{values['recall']:8.4f} {values['f1']:8.4f} {values['macro_f1']:9.4f}"
        )
    if args.out:
        _write_outputs(Path(args.out), results, y_eval, predictions, history_path)
        print(f"Saved metrics and figures to {args.out}")


if __name__ == "__main__":
    main()
