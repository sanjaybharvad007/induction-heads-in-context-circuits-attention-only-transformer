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
