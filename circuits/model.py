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

    def patterns(self, x, x_query=None, x_key=None):
        """Attention weights, (batch, heads, destination, source). The query and key
        sides can be given different inputs, to cut one path into the layer."""
        x_query, x_key = (x if x_query is None else x_query), (x if x_key is None else x_key)
        q, k = torch.einsum("btd,hde->bhte", x_query, self.W_Q), torch.einsum("btd,hde->bhte", x_key, self.W_K)
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.head_width)
        future = torch.triu(torch.ones(x.shape[1], x.shape[1], dtype=torch.bool, device=x.device), diagonal=1)
        return scores.masked_fill(future, float("-inf")).softmax(dim=-1)

    def head_outputs(self, x, x_query=None, x_key=None, x_value=None):
        """What each head adds to the residual stream, (batch, heads, position, width)."""
        pattern = self.patterns(x, x_query, x_key)
        v = torch.einsum("btd,hde->bhte", x if x_value is None else x_value, self.W_V)
        return torch.einsum("bhte,hed->bhtd", pattern @ v, self.W_O), pattern


class Transformer(nn.Module):
    def __init__(self, config: Config, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.config = config
        self.embed = nn.Embedding(config.vocab, config.width)
        self.position = nn.Parameter(0.02 * torch.randn(config.max_len, config.width))
        self.attention = nn.ModuleList(AttentionLayer(config.width, config.heads) for _ in range(config.layers))
        self.mlps = nn.ModuleList(nn.Sequential(nn.Linear(config.width, 4 * config.width), nn.GELU(), nn.Linear(4 * config.width, config.width)) for _ in range(config.layers)) if config.mlp else None
        self.unembed = nn.Linear(config.width, config.vocab, bias=False)

    def forward(self, tokens, ablate=None, patch=None, cache=None, sever=None):
        """Logits for the next token at every position.

        ablate: {(layer, head): "zero" | "mean"}: remove a head, or replace its output at
                every position by its average over the batch and positions.
        patch:  {(layer, head): tensor}: replace a head's output by one recorded elsewhere.
        cache:  a dict to fill with "pattern", "head_out" (per layer) and "resid" (the stream before each layer).
        sever:  {first-layer head: "Q" | "K" | "V" | a string of several}: hide that head's output from the
                queries, keys or values of the second layer, while everything else still sees it.
        """
        x = self.embed(tokens) + self.position[: tokens.shape[1]]
        first_layer_out = None
        for layer, attn in enumerate(self.attention):
            if cache is not None:
                cache.setdefault("resid", []).append(x)
            views = {}
            if sever and layer == 1:
                for side in "QKV":
                    hidden = [h for h, sides in sever.items() if side in sides]
                    if hidden:
                        views[side] = x - first_layer_out[:, hidden].sum(dim=1)
            out, pattern = attn.head_outputs(x, views.get("Q"), views.get("K"), views.get("V"))
            if ablate or patch:
                out = out.clone()
                for h in range(attn.heads):
                    how = (ablate or {}).get((layer, h))
                    if how == "zero":
                        out[:, h] = 0.0
                    elif how == "mean":
                        out[:, h] = out[:, h].mean(dim=(0, 1), keepdim=True)
                    elif how is not None:
                        raise ValueError(f"unknown ablation {how!r}")
                    if patch and (layer, h) in patch:
                        out[:, h] = patch[(layer, h)]
            if cache is not None:
                cache.setdefault("pattern", []).append(pattern)
                cache.setdefault("head_out", []).append(out)
            if layer == 0:
                first_layer_out = out
            x = x + out.sum(dim=1)
            if self.mlps is not None:
                x = x + self.mlps[layer](x)
        return self.unembed(x)

    def n_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def save(self, path, **extra):
        torch.save({"config": asdict(self.config), "state": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(Config(**blob["config"]))
        model.load_state_dict(blob["state"])
        return model.eval(), blob
