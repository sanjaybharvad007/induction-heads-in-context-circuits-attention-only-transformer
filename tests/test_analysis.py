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
