"""baseline-urile 0-3 pentru clasificare, cu care comparam CNN-ul."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

# acest fisier antreneaza si aplica cele patru metode de referinta din sectiunea 5.

Classifier: TypeAlias = DummyClassifier | LogisticRegression
BaselineModels: TypeAlias = dict[str, Classifier]


# alege trasaturile pe care le vede fiecare baseline.
def _features(name: str, x: np.ndarray, density: np.ndarray) -> np.ndarray:
    if name in ("baseline_0_majority", "baseline_1_random"):
        return np.zeros((len(x), 1), dtype=np.float32)
    if name == "baseline_2_density_logreg":
        return density.reshape(-1, 1)
    if name == "baseline_3_pixel_logreg":
        return x.reshape(len(x), -1)
    raise ValueError(f"Unknown classification baseline {name!r}")


# antreneaza clasa majoritara, ghicitul aleator si cele doua regresii logistice.
def fit_baselines(
    x_train: np.ndarray, y_train: np.ndarray, density_train: np.ndarray, seed: int = 0
) -> BaselineModels:
    """invata baseline-urile 0-3 pe datele de antrenare."""
    x_train = np.asarray(x_train, dtype=np.float32)
    y_train = np.asarray(y_train).reshape(-1)
    density_train = np.asarray(density_train, dtype=np.float32).reshape(-1)
    if x_train.ndim < 2 or len(x_train) == 0:
        raise ValueError("x_train must contain at least one sample")
    if len(x_train) != len(y_train) or len(y_train) != len(density_train):
        raise ValueError("x_train, y_train, and density_train must have equal lengths")

    models: BaselineModels = {
        "baseline_0_majority": DummyClassifier(strategy="most_frequent"),
        "baseline_1_random": DummyClassifier(strategy="stratified", random_state=seed),
        "baseline_2_density_logreg": LogisticRegression(),
        "baseline_3_pixel_logreg": LogisticRegression(max_iter=2000),
    }
    for name, model in models.items():
        model.fit(_features(name, x_train, density_train), y_train)
    return models


# intoarce predictiile 0/1 ale fiecarui baseline pentru un split.
def predict_baselines(
    models: BaselineModels, x: np.ndarray, density: np.ndarray
) -> dict[str, np.ndarray]:
    """aplica toate baseline-urile si intoarce cate un vector de etichete."""
    x = np.asarray(x, dtype=np.float32)
    density = np.asarray(density, dtype=np.float32).reshape(-1)
    if x.ndim < 2 or len(x) != len(density):
        raise ValueError("x and density must contain the same number of samples")
    return {
        name: np.asarray(model.predict(_features(name, x, density)), dtype=np.int64)
        for name, model in models.items()
    }
