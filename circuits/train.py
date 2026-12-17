"""Training on repeated sequences, with the loss split into the part that can
only be guessed (the first copy) and the part that can be copied (the second)."""
import math
import time

import torch

from . import analysis, data
from .model import Config, Transformer


def losses(model, tokens, length: int, **kw):
    """Cross-entropy of next-token prediction: (first copy, second copy)."""
    logits = model(tokens, **kw)
    ce = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1), reduction="none").view(len(tokens), -1)
    return ce[:, : length - 1].mean(), ce[:, data.second_copy_positions(length)].mean()
