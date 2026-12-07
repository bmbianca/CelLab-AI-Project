"""metrici si instrumente pentru evaluarea modelelor de regresie."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from cellab.nn_reg.baselines import fit_baselines, predict_baselines
from cellab.nn_reg.data import load_split
from cellab.nn_reg.model import CNNRegressor

# acest fisier masoara performanta modelelor si salveaza tabelele si graficele.

# calculeaza erorile in spatiul logaritmic si in numarul real de generatii.
def scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return log-target MSE/MAE/R² and MAE after converting to generations."""
    true_values = np.asarray(y_true, dtype=np.float64).reshape(-1)
    predicted_values = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if len(true_values) == 0:
        raise ValueError("y_true and y_pred must contain at least one value")
    if len(true_values) != len(predicted_values):
        raise ValueError("y_true and y_pred must have equal lengths")
    if not np.isfinite(true_values).all() or not np.isfinite(predicted_values).all():
        raise ValueError("y_true and y_pred must contain only finite values")

    try:
        with np.errstate(over="raise", invalid="raise"):
            generation_true = np.expm1(true_values)
            generation_pred = np.expm1(predicted_values)
    except FloatingPointError as error:
        raise ValueError(
            "Targets overflow when converted back to generations"
        ) from error
    return {
        "mse": float(mean_squared_error(true_values, predicted_values)),
        "mae": float(mean_absolute_error(true_values, predicted_values)),
        "r2": float(r2_score(true_values, predicted_values)),
        "mae_generations": float(
            mean_absolute_error(generation_true, generation_pred)
        ),
    }


# aplica reteaua pe loturi mici si strange predictiile intr-un singur sir.
def _predict_model(
    model: CNNRegressor, x: np.ndarray, batch_size: int = 128
) -> np.ndarray:
    model.eval()
    predictions: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(x[start : start + batch_size])
            predictions.append(model(batch).cpu().numpy())
    return np.concatenate(predictions).astype(np.float32, copy=False)


# scrie tabelul cu metrici si creeaza graficele cerute pentru raport.
def _write_outputs(
    output_dir: Path,
    results: dict[str, dict[str, float]],
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    history_path: Path | None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metric_names = ("mse", "mae", "r2", "mae_generations")
    with (output_dir / "metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as metrics_file:
        writer = csv.DictWriter(metrics_file, fieldnames=("model", *metric_names))
        writer.writeheader()
        for model_name, metric_values in results.items():
            writer.writerow({"model": model_name, **metric_values})

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if "cnn" in predictions:
        actual_generations = np.expm1(y_true)
        predicted_generations = np.expm1(predictions["cnn"])
        figure, axis = plt.subplots()
        axis.scatter(actual_generations, predicted_generations, alpha=0.45, s=12)
        lower = min(float(actual_generations.min()), float(predicted_generations.min()))
        upper = max(float(actual_generations.max()), float(predicted_generations.max()))
        axis.plot((lower, upper), (lower, upper), "r--", label="y = x")
        axis.set(xlabel="Generații reale", ylabel="Generații prezise")
        axis.legend()
        figure.tight_layout()
        figure.savefig(output_dir / "prediction_vs_truth.png", dpi=150)
        plt.close(figure)

    if history_path is not None and history_path.exists():
        history = np.genfromtxt(history_path, delimiter=",", names=True)
        if history.size:
            figure, axis = plt.subplots()
            axis.plot(history["epoch"], history["train_loss"], label="train MSE")
            axis.plot(history["epoch"], history["val_loss"], label="validation MSE")
            axis.plot(history["epoch"], history["val_mae"], label="validation MAE")
            axis.set(xlabel="Epocă", ylabel="Metrică pe ținta logaritmică")
            axis.legend()
            figure.tight_layout()
            figure.savefig(output_dir / "training_curves.png", dpi=150)
            plt.close(figure)


# citeste argumentele comenzii si ruleaza evaluarea pe splitul ales.
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate regression baselines and an optional CNN checkpoint."
    )
    parser.add_argument("--data", required=True, help="Dataset folder")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--checkpoint", help="Path to best.pt; omitted for baselines only")
    parser.add_argument("--out", required=True, help="Directory for metrics and figures")
    args = parser.parse_args()

    x_train, y_train, density_train = load_split(args.data, "train")
    x_eval, y_eval, density_eval = load_split(args.data, args.split)
    baseline_models = fit_baselines(x_train, y_train, density_train)
    predictions = predict_baselines(baseline_models, x_eval, density_eval)
    results = {
        name: scores(y_eval, prediction)
        for name, prediction in predictions.items()
    }

    history_path: Path | None = None
    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint)
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True
        )
        config = checkpoint["config"]
        model = CNNRegressor(channels=int(config["channels"]))
        model.load_state_dict(checkpoint["model_state_dict"])
        predictions["cnn"] = _predict_model(model, x_eval)
        results["cnn"] = scores(y_eval, predictions["cnn"])
        history_path = checkpoint_path.parent / "history.csv"

    output_dir = Path(args.out)
    _write_outputs(output_dir, results, y_eval, predictions, history_path)
    print(f"Split: {args.split}")
    print(f"{'Model':30} {'MSE':>10} {'MAE':>10} {'R²':>10} {'MAE gen.':>12}")
    for name, metric_values in results.items():
        print(
            f"{name:30} {metric_values['mse']:10.4f} "
            f"{metric_values['mae']:10.4f} {metric_values['r2']:10.4f} "
            f"{metric_values['mae_generations']:12.4f}"
        )
    print(f"Saved metrics and figures to {output_dir}")


if __name__ == "__main__":
    main()
