"""Measurements that identify what each attention head does."""
import torch

from . import data


@torch.no_grad()
def head_scores(model, tokens, length: int) -> dict:
    """For every head, the average attention it pays, from positions in the second copy, to three places:

    induction: the token *after* the previous occurrence of the current token (the answer).
    previous:  the token immediately before the current one.
    duplicate: the previous occurrence of the current token itself.

    Each is a list [layer][head] of numbers in [0, 1].
    """
    cache = {}
    model(tokens, cache=cache)
    dest = torch.arange(length + 1, 2 * length)                  # second-copy positions that have an answer after their twin
    out = {"induction": [], "previous": [], "duplicate": []}
    for pattern in cache["pattern"]:
        out["induction"].append(pattern[:, :, dest, dest - length + 1].mean(dim=(0, 2)).tolist())
        out["previous"].append(pattern[:, :, dest, dest - 1].mean(dim=(0, 2)).tolist())
        out["duplicate"].append(pattern[:, :, dest, dest - length].mean(dim=(0, 2)).tolist())
    return out


@torch.no_grad()
def offset_profile(model, tokens, length: int, layer: int = 0, max_offset: int = 4) -> list:
    """Where a layer's heads look relative to the current position, averaged over
    second-copy positions. For each head: attention to offsets 0, -1, ..., -max_offset,
    then to the start marker, then to everything else."""
    cache = {}
    model(tokens, cache=cache)
    pattern = cache["pattern"][layer]
    dest = torch.arange(length + 1, 2 * length)
    out = []
    for h in range(pattern.shape[1]):
        near = [float(pattern[:, h, dest, dest - k].mean()) for k in range(max_offset + 1)]
        start = float(pattern[:, h, dest, 0].mean())
        out.append(near + [start, max(0.0, 1.0 - sum(near) - start)])
    return out
