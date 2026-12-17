import math

import pytest
import torch

from circuits import analysis, data
from circuits.model import Config, Transformer
from circuits.train import chance, losses, train

LENGTH, VOCAB = 6, 12


class Fake:
    """Stands in for a model: returns chosen attention patterns."""

    def __init__(self, patterns):
        self.patterns = patterns

    def __call__(self, tokens, cache=None, **kw):
        cache["pattern"] = self.patterns


def one_hot_pattern(target):
    """One head that puts all its attention on target(t) from every position t."""
    t = 2 * LENGTH + 1
    p = torch.zeros(1, 1, t, t)
    for dest in range(t):
        p[0, 0, dest, max(0, min(dest, target(dest)))] = 1.0
    return p


@pytest.mark.parametrize("target,expected", [(lambda t: t - LENGTH + 1, "induction"), (lambda t: t - 1, "previous"), (lambda t: t - LENGTH, "duplicate")])
def test_scores_recognise_hand_made_heads(target, expected):
    tokens = torch.zeros(1, 2 * LENGTH + 1, dtype=torch.long)
    scores = analysis.head_scores(Fake([one_hot_pattern(target)]), tokens, LENGTH)
    for name in ("induction", "previous", "duplicate"):
        assert scores[name][0][0] == pytest.approx(1.0 if name == expected else 0.0)
