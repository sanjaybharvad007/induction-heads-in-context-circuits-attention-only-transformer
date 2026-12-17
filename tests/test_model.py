import pytest
import torch

from circuits import data
from circuits.model import Config, Transformer

CFG = Config(vocab=12, width=32, layers=2, heads=2, max_len=40)
MODEL = Transformer(CFG, seed=0).eval()
G = torch.Generator().manual_seed(0)
TOKENS = data.repeated(5, 6, 12, G)


def test_repeated_sequences_have_the_right_shape_and_structure():
    assert TOKENS.shape == (5, 13) and (TOKENS[:, 0] == data.BOS).all()
    assert torch.equal(TOKENS[:, 1:7], TOKENS[:, 7:13]) and TOKENS[:, 1:].min() >= 1 and TOKENS.max() < 12
    three = data.repeated(2, 4, 12, G, repeats=3)
    assert three.shape == (2, 13) and torch.equal(three[:, 1:5], three[:, 9:13])
    control = data.unrepeated(200, 6, 12, G)
    assert control.shape == (200, 13) and not torch.equal(control[:, 1:7], control[:, 7:13])


def test_corruption_changes_only_the_first_copy():
    bad = data.corrupt_first_copy(TOKENS, 6, 12, G)
    assert torch.equal(bad[:, 7:], TOKENS[:, 7:]) and torch.equal(bad[:, 0], TOKENS[:, 0]) and not torch.equal(bad[:, 1:7], TOKENS[:, 1:7])
    assert data.second_copy_positions(6) == slice(6, 12)


def test_no_position_sees_the_future():
    base = MODEL(TOKENS)
    for t in range(1, 13):
        changed = TOKENS.clone()
        changed[:, t:] = (changed[:, t:] % 11) + 1
        assert torch.allclose(MODEL(changed)[:, :t], base[:, :t], atol=1e-5)
