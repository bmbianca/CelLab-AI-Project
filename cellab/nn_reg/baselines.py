"""modele simple folosite pentru comparatia cu reteaua neuronala."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge

# acest fisier antreneaza si foloseste cele trei metode de referinta.

Regressor: TypeAlias = DummyRegressor | LinearRegression | Ridge
BaselineModels: TypeAlias = dict[str, Regressor]


# antreneaza media, regresia pe densitate si ridge pe pixelii grilei.
def fit_baselines(
    x_train: np.ndarray, y_train: np.ndarray, density_train: np.ndarray
) -> BaselineModels:
    """invata cele trei modele de referinta folosind datele de antrenare."""
    x_train = np.asarray(x_train)
    y_train = np.asarray(y_train, dtype=np.float32).reshape(-1)
    density_train = np.asarray(density_train, dtype=np.float32).reshape(-1, 1)

    if x_train.ndim < 2 or len(x_train) == 0:
        raise ValueError("x_train must contain at least one sample")
    if len(x_train) != len(y_train) or len(y_train) != len(density_train):
        raise ValueError("x_train, y_train, and density_train must have equal lengths")

    models: BaselineModels = {
        "baseline_0_mean": DummyRegressor(strategy="mean"),
        "baseline_1_density_linear": LinearRegression(),
        "baseline_2_pixel_ridge": Ridge(),
    }
    models["baseline_0_mean"].fit(np.zeros((len(y_train), 1)), y_train)
    models["baseline_1_density_linear"].fit(density_train, y_train)
    models["baseline_2_pixel_ridge"].fit(
        x_train.reshape(len(x_train), -1), y_train
    )
    return models


# calculeaza predictiile fiecarui model pentru imaginile si densitatile primite.
def predict_baselines(
    models: BaselineModels, x: np.ndarray, density: np.ndarray
) -> dict[str, np.ndarray]:
    """intoarce predictiile celor trei modele pentru un split."""
    x = np.asarray(x)
    density = np.asarray(density, dtype=np.float32).reshape(-1, 1)
    if x.ndim < 2 or len(x) != len(density):
        raise ValueError("x and density must contain the same number of samples")

    predictions: dict[str, np.ndarray] = {}
    for name, model in models.items():
        if name == "baseline_0_mean":
            features = np.zeros((len(x), 1))
        elif name == "baseline_1_density_linear":
            features = density
        elif name == "baseline_2_pixel_ridge":
            features = x.reshape(len(x), -1)
        else:
            raise ValueError(f"Unknown regression baseline {name!r}")
        predictions[name] = np.asarray(model.predict(features), dtype=np.float32)
    return predictions
