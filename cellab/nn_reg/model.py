"""reteaua convolutionala care prezice numarul de pasi ramasi."""

from __future__ import annotations

import torch
from torch import nn

# acest fisier defineste reteaua care invata din grilele Game of Life.

# construieste reteaua convolutiva si capul care produce o singura valoare.
class CNNRegressor(nn.Module):
    """model convolutiv cu pooling global pentru grile toroidale."""

    # pregateste straturile convolutionale si straturile finale de regresie.
    def __init__(self, channels: int = 32) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError("channels must be a positive integer")

        channel_widths = (channels, 2 * channels, 2 * channels, 2 * channels)
        layers: list[nn.Module] = []
        in_channels = 1
        for out_channels in channel_widths:
            layers.extend(
                (
                    nn.Conv2d(
                        in_channels,
                        out_channels,
                        kernel_size=3,
                        padding=1,
                        padding_mode="circular",
                    ),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(),
                )
            )
            in_channels = out_channels

        self.features = nn.Sequential(*layers)
        pooled_features = 2 * channel_widths[-1]
        self.regression_head = nn.Sequential(
            nn.Linear(pooled_features, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    # calculeaza o predictie pentru fiecare grila din lotul primit.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.features(x)
        pooled = torch.cat(
            (features.mean(dim=(2, 3)), features.amax(dim=(2, 3))), dim=1
        )
        return self.regression_head(pooled).squeeze(-1)
