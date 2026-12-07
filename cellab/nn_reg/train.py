"""Training loop for the toroidal CNN regression experiment."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cellab.nn_reg.data import load_split
from cellab.nn_reg.model import CNNRegressor

# acest fisier antreneaza reteaua, verifica validarea si salveaza cel mai bun model.

# aplica aceeasi rotatie si aceeasi translatatie circulara imaginilor dintr-un lot.
def _augment_batch(x: torch.Tensor) -> torch.Tensor:
    rotations = int(torch.randint(0, 4, ()).item())
    shift_y = int(torch.randint(0, x.shape[-2], ()).item())
    shift_x = int(torch.randint(0, x.shape[-1], ()).item())
    x = torch.rot90(x, rotations, dims=(-2, -1))
    return torch.roll(x, shifts=(shift_y, shift_x), dims=(-2, -1))


# masoara eroarea medie si eroarea absoluta pe splitul de evaluare.
def _evaluate(
    model: CNNRegressor, loader: DataLoader[tuple[torch.Tensor, torch.Tensor]]
) -> tuple[float, float]:
    criterion = nn.MSELoss(reduction="sum")
    total_loss = 0.0
    total_absolute_error = 0.0
    total_samples = 0
    model.eval()
    with torch.inference_mode():
        for x_batch, y_batch in loader:
            predictions = model(x_batch)
            total_loss += float(criterion(predictions, y_batch).item())
            total_absolute_error += float(
                torch.abs(predictions - y_batch).sum().item()
            )
            total_samples += len(y_batch)
    if total_samples == 0:
        raise ValueError("Cannot evaluate an empty dataset split")
    return total_loss / total_samples, total_absolute_error / total_samples


# antreneaza reteaua si opreste rularea daca eroarea de validare nu mai scade.
def train_model(
    data_dir: str | Path,
    output_dir: str | Path,
    *,
    lr: float = 1e-3,
    channels: int = 32,
    augment: bool = False,
    seed: int = 0,
    epochs: int = 100,
    patience: int = 10,
    batch_size: int = 128,
) -> dict[str, float | int]:
    """Train on the train split and early-stop on validation MSE."""
    if lr <= 0:
        raise ValueError("lr must be positive")
    if epochs <= 0 or patience <= 0 or batch_size <= 0:
        raise ValueError("epochs, patience, and batch_size must be positive")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)

    x_train, y_train, _ = load_split(data_dir, "train")
    x_val, y_val, _ = load_split(data_dir, "val")
    train_dataset = TensorDataset(
        torch.from_numpy(x_train), torch.from_numpy(y_train)
    )
    val_dataset = TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val))
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = CNNRegressor(channels=channels)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_path / "best.pt"
    history_path = output_path / "history.csv"
    config = {
        "data": str(data_dir),
        "lr": lr,
        "channels": channels,
        "augment": augment,
        "seed": seed,
        "epochs": epochs,
        "patience": patience,
        "batch_size": batch_size,
        "weight_decay": 1e-4,
        "device": "cpu",
    }
    with (output_path / "config.json").open("w", encoding="utf-8") as config_file:
        json.dump(config, config_file, indent=2)

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    with history_path.open("w", newline="", encoding="utf-8") as history_file:
        history_writer = csv.DictWriter(
            history_file,
            fieldnames=("epoch", "train_loss", "val_loss", "val_mae"),
        )
        history_writer.writeheader()

        for epoch in range(1, epochs + 1):
            model.train()
            total_train_loss = 0.0
            total_train_samples = 0
            for x_batch, y_batch in train_loader:
                if augment:
                    x_batch = _augment_batch(x_batch)
                optimizer.zero_grad(set_to_none=True)
                predictions = model(x_batch)
                loss = criterion(predictions, y_batch)
                loss.backward()
                optimizer.step()
                total_train_loss += float(loss.item()) * len(y_batch)
                total_train_samples += len(y_batch)

            train_loss = total_train_loss / total_train_samples
            val_loss, val_mae = _evaluate(model, val_loader)
            history_writer.writerow(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_mae": val_mae,
                }
            )
            history_file.flush()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                epochs_without_improvement = 0
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": config,
                        "epoch": epoch,
                        "val_loss": val_loss,
                    },
                    checkpoint_path,
                )
            else:
                epochs_without_improvement += 1

            print(
                f"epoch={epoch:03d} train_mse={train_loss:.6f} "
                f"val_mse={val_loss:.6f} val_mae={val_mae:.6f}"
            )
            if epochs_without_improvement >= patience:
                print(f"Early stopping after epoch {epoch}; best epoch={best_epoch}")
                break

    return {"best_epoch": best_epoch, "best_val_loss": best_val_loss}


# citeste optiunile din terminal si porneste antrenarea.
def main() -> None:
    parser = argparse.ArgumentParser(description="Train the regression CNN.")
    parser.add_argument("--data", required=True, help="Dataset folder")
    parser.add_argument("--out", required=True, help="Run output folder")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    result = train_model(
        args.data,
        args.out,
        lr=args.lr,
        channels=args.channels,
        augment=args.augment,
        seed=args.seed,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
    )
    print(
        f"Best validation MSE: {result['best_val_loss']:.6f} "
        f"at epoch {result['best_epoch']}"
    )


if __name__ == "__main__":
    main()
