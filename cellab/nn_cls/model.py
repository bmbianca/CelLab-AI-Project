"""reteaua convolutionala care prezice daca lumea se stabilizeaza in <= 20 de generatii."""

from __future__ import annotations

import torch
from torch import nn

# acest fisier defineste CNN-ul din sectiunea 4 a ghidului, cu un singur logit la iesire.


# straturi convolutionale circulare (lumea e toroidala) + pooling global + cap de clasificare.
class CNNClassifier(nn.Module):
    """CNN mic pentru grile toroidale; iesirea este un logit (fara sigmoid)."""

    # construieste cele 4 blocuri Conv+BN+ReLU si capul Linear 64 -> Dropout -> Linear 1.
    def __init__(self, channels: int = 32) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError("channels must be a positive integer")

        widths = (channels, 2 * channels, 2 * channels, 2 * channels)
        layers: list[nn.Module] = []
        in_channels = 1
        for out_channels in widths:
            layers += [
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    padding=1,
                    padding_mode="circular",
                ),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(),
            ]
            in_channels = out_channels

        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Linear(2 * widths[-1], 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    # intoarce un logit pentru fiecare grila din lot, cu forma (batch,).
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.features(x)
        pooled = torch.cat((features.mean(dim=(2, 3)), features.amax(dim=(2, 3))), dim=1)
        return self.classifier(pooled).squeeze(-1)
