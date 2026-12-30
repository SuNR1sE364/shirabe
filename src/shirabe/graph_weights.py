"""Keep autocast linear weights alive outside a CUDA graph's replay region."""

from collections.abc import Callable

import torch
from torch import nn


class GraphWeights(nn.Module):
    """Bind only AMP linear projections during capture, leaving other parameters untouched."""

    def __init__(self, model: nn.Module, dtype: torch.dtype | None, prefixes: tuple[str, ...]):
        super().__init__()
        self.model = model
        self.casts = {}
        if dtype is not None:
            for name, layer in model.named_modules():
                if isinstance(layer, nn.Linear) and name.startswith(prefixes):
                    for key, param in layer.named_parameters(recurse=False):
                        if param.dtype == torch.float32:
                            self.casts[f"model.{name}.{key}"] = param.detach().to(dtype)

    def forward(self, operation: Callable):
        return operation()

    def capture_call(self, operation: Callable):
        if not self.casts:
            return operation()
        # The LM head shares the embedding's storage. Only its linear use is
        # autocast; replacing the embedding would also round the residual path.
        return torch.func.functional_call(self, self.casts, (operation,), tie_weights=False)
