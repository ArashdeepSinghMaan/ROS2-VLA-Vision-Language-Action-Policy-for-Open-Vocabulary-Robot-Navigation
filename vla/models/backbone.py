"""Multimodal transformer backbone (pre-norm) with LoRA-addressable linear layers."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d, heads, ffn, dropout=0.0):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.fc1, self.fc2 = nn.Linear(d, ffn), nn.Linear(ffn, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad_mask=None):
        B, T, D = x.shape
        y = self.n1(x)
        q, k, v = (f(y).view(B, T, self.h, D // self.h).transpose(1, 2) for f in (self.q, self.k, self.v))
        mask = None
        if pad_mask is not None:
            mask = (~pad_mask)[:, None, None, :]  # True = attend
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.drop(self.o(a.transpose(1, 2).reshape(B, T, D)))
        x = x + self.drop(self.fc2(F.gelu(self.fc1(self.n2(x)))))
        return x


class Backbone(nn.Module):
    def __init__(self, d=96, layers=4, heads=4, ffn=192, dropout=0.1):
        super().__init__()
        self.blocks = nn.ModuleList(Block(d, heads, ffn, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(d)

    def forward(self, x, pad_mask=None):
        for b in self.blocks:
            x = b(x, pad_mask)
        return self.norm(x)
