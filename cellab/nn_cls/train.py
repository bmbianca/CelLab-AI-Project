"""bucla de antrenare pentru CNN-ul de clasificare (early stopping pe macro-F1 de validare)."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cellab.nn_cls.data import load_split
from cellab.nn_cls.evaluate import scores
from cellab.nn_cls.model import CNNClassifier

# acest fisier antreneaza reteaua, o evalueaza pe validare la fiecare epoca si salveaza best.pt.


# aceeasi rotatie cu 90 de grade si aceeasi translatie circulara pentru tot lotul.
def _augment_batch(x: torch.Tensor) -> torch.Tensor:
    rotations = int(torch.randint(0, 4, ()).item())
    shift_y = int(torch.randint(0, x.shape[-2], ()).item())
    shift_x = int(torch.randint(0, x.shape[-1], ()).item())
    x = torch.rot90(x, rotations, dims=(-2, -1))
    return torch.roll(x, shifts=(shift_y, shift_x), dims=(-2, -1))


# loss-ul mediu BCE, acuratetea si macro-F1 pe un split (prag 0 pe logit = 0.5 pe probabilitate).
def _evaluate(
    model: CNNClassifier, loader: DataLoader[tuple[torch.Tensor, torch.Tensor]]
) -> tuple[float, float, float]:
    criterion = nn.BCEWithLogitsLoss(reduction="sum")
    total_loss = 0.0
    true_labels: list[np.ndarray] = []
    predicted_labels: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for x_batch, y_batch in loader:
            logits = model(x_batch)
            total_loss += float(criterion(logits, y_batch).item())
            true_labels.append(y_batch.numpy().astype(np.int64))
            predicted_labels.append((logits > 0).numpy().astype(np.int64))
    if not true_labels:
        raise ValueError("Cannot evaluate an empty dataset split")
    y_true = np.concatenate(true_labels)
    metrics = scores(y_true, np.concatenate(predicted_labels))
    return total_loss / len(y_true), metrics["accuracy"], metrics["macro_f1"]


# antreneaza CNN-ul si se opreste dupa `patience` epoci fara crestere a macro-F1 pe validare.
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
    weight_decay: float = 1e-4,
) -> dict[str, float | int]:
    """antreneaza pe train, alege epoca cu cel mai mare macro-F1 pe val."""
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
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train.astype(np.float32))),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val.astype(np.float32))),
        batch_size=batch_size,
        shuffle=False,
    )

    model = CNNClassifier(channels=channels)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_path / "best.pt"
    config = {
        "data": str(data_dir),
        "lr": lr,
        "channels": channels,
        "augment": augment,
        "seed": seed,
        "epochs": epochs,
        "patience": patience,
        "batch_size": batch_size,
        "weight_decay": weight_decay,
        "device": "cpu",
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
    }
    with (output_path / "config.json").open("w", encoding="utf-8") as config_file:
        json.dump(config, config_file, indent=2)

    best_val_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    start_time = time.perf_counter()
    with (output_path / "history.csv").open("w", newline="", encoding="utf-8") as history_file:
        history_writer = csv.DictWriter(
            history_file,
            fieldnames=("epoch", "train_loss", "val_loss", "val_acc", "val_macro_f1"),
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
                loss = criterion(model(x_batch), y_batch)
                loss.backward()
                optimizer.step()
                total_train_loss += float(loss.item()) * len(y_batch)
                total_train_samples += len(y_batch)

            train_loss = total_train_loss / total_train_samples
            val_loss, val_acc, val_f1 = _evaluate(model, val_loader)
            history_writer.writerow(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "val_macro_f1": val_f1,
                }
            )
            history_file.flush()

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_epoch = epoch
                epochs_without_improvement = 0
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": config,
                        "epoch": epoch,
                        "val_macro_f1": val_f1,
                    },
                    checkpoint_path,
                )
            else:
                epochs_without_improvement += 1

            print(
                f"epoch={epoch:03d} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                f"val_acc={val_acc:.4f} val_macro_f1={val_f1:.4f}"
            )
            if epochs_without_improvement >= patience:
                print(f"Early stopping after epoch {epoch}; best epoch={best_epoch}")
                break

    result: dict[str, float | int] = {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "stopped_epoch": epoch,
        "train_seconds": time.perf_counter() - start_time,
    }
    with (output_path / "result.json").open("w", encoding="utf-8") as result_file:
        json.dump(result, result_file, indent=2)
    return result


# citeste optiunile din terminal si porneste antrenarea.
def main() -> None:
    parser = argparse.ArgumentParser(description="Train the classification CNN.")
    parser.add_argument("--data", required=True, help="Dataset folder")
    parser.add_argument("--out", required=True, help="Run output folder, e.g. runs/cls_base")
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
        f"Best validation macro-F1: {result['best_val_macro_f1']:.4f} "
        f"at epoch {result['best_epoch']} ({result['train_seconds']:.1f}s)"
    )


if __name__ == "__main__":
    main()
