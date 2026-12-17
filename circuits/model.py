"""An attention-only transformer with every head exposed.

No layer norm and (by default) no MLP, as in "A Mathematical Framework for
Transformer Circuits": each head reads from the residual stream and adds its
output back, so the model is a sum of paths that can be measured one by one.

Every forward pass can record what each head did, and can replace a head's
output with zeros, its average, or its output on a different input.
"""
import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn


@dataclass
class Config:
    vocab: int = 32
    width: int = 64
    layers: int = 2
    heads: int = 4
    max_len: int = 64
    mlp: bool = False


class AttentionLayer(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads, self.head_width = heads, width // heads
        scale = 1.0 / math.sqrt(width)
        self.W_Q, self.W_K, self.W_V = (nn.Parameter(torch.randn(heads, width, self.head_width) * scale) for _ in range(3))
        self.W_O = nn.Parameter(torch.randn(heads, self.head_width, width) * scale)
