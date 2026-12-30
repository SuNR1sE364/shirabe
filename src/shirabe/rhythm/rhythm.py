"""Residual convolution and peak selection shared with the earlier rhythm models."""

import numpy as np
from torch import nn


class Block(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.branch = nn.Sequential(
            nn.BatchNorm1d(width), nn.SiLU(),
            nn.Conv1d(width, width, 5, padding=2*dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(width), nn.SiLU(), nn.Dropout(.1),
            nn.Conv1d(width, width, 1),
        )

    def forward(self, x):
        return x + self.branch(x)


def peaks(scores, threshold):
    """Local maxima within ±20 ms, earliest wins ties."""
    s = np.pad(scores, 2, constant_values=-np.inf)
    return np.flatnonzero((scores >= threshold) & (scores > s[:-4]) & (scores > s[1:-3])
                          & (scores >= s[3:-1]) & (scores >= s[4:]))
