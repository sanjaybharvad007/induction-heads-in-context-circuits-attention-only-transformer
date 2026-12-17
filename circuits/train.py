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


def train(config: Config, steps: int, lengths=(8, 16), batch: int = 64, lr: float = 1e-3, seed: int = 0, log_every: int = 100, track_heads: bool = True, weight_decay: float = 0.01):
    """Train on sequences whose block length is drawn from `lengths` (inclusive) each step.
    Returns (model, log). Each log entry has the two losses on fresh data and, if
    track_heads, the strongest induction and previous-token scores among the heads."""
    model = Transformer(config, seed)
    g = torch.Generator().manual_seed(seed + 1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    log, t0 = [], time.time()
    probe_len = lengths[1]
    probe = data.repeated(256, probe_len, config.vocab, torch.Generator().manual_seed(999))
    for step in range(1, steps + 1):
        length = int(torch.randint(lengths[0], lengths[1] + 1, (1,), generator=g))
        tokens = data.repeated(batch, length, config.vocab, g)
        first, second = losses(model, tokens, length)
        loss = (first * (length - 1) + second * length) / (2 * length - 1)          # the plain mean over all positions
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % log_every == 0 or step == steps:
            with torch.no_grad():
                a, b = losses(model, probe, probe_len)
                entry = {"step": step, "first": float(a), "second": float(b), "seconds": time.time() - t0}
                if track_heads:
                    scores = analysis.head_scores(model, probe, probe_len)
                    entry["induction"] = max(max(row) for row in scores["induction"])
                    entry["previous"] = max(max(row) for row in scores["previous"])
            log.append(entry)
    return model.eval(), log


def chance(vocab: int) -> float:
    """Loss of guessing uniformly among the vocab - 1 ordinary tokens."""
    return math.log(vocab - 1)
