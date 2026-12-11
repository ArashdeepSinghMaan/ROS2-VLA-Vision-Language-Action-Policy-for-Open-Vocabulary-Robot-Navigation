"""Minimal LoRA (Hu et al., 2021) for nn.Linear layers."""
import math

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.r = r
        self.scale = alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.A.t() @ self.B.t()) * self.scale

    @torch.no_grad()
    def merge(self) -> nn.Linear:
        """Fold the low-rank update into the base weight (for export / deployment)."""
        self.base.weight += (self.B @ self.A) * self.scale
        return self.base


def apply_lora(module: nn.Module, targets=("q", "k", "v", "o", "fc1", "fc2"), r=8, alpha=16.0):
    """Replace matching nn.Linear children (recursively) with LoRALinear wrappers."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in targets:
            setattr(module, name, LoRALinear(child, r, alpha))
        else:
            apply_lora(child, targets, r, alpha)
    return module


def merge_lora(module: nn.Module):
    for name, child in list(module.named_children()):
        if isinstance(child, LoRALinear):
            setattr(module, name, child.merge())
        else:
            merge_lora(child)
    return module
