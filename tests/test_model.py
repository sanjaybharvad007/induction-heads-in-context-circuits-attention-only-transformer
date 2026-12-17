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


def test_attention_patterns_are_causal_distributions():
    cache = {}
    MODEL(TOKENS, cache=cache)
    assert len(cache["pattern"]) == 2 and cache["pattern"][0].shape == (5, 2, 13, 13)
    for p in cache["pattern"]:
        assert torch.allclose(p.sum(-1), torch.ones(5, 2, 13), atol=1e-5) and (p.triu(1) == 0).all()
    assert cache["head_out"][1].shape == (5, 2, 13, 32) and len(cache["resid"]) == 2


def test_the_model_is_the_sum_of_its_heads():
    cache = {}
    logits = MODEL(TOKENS, cache=cache)
    stream = MODEL.embed(TOKENS) + MODEL.position[:13]
    assert torch.allclose(cache["resid"][0], stream)
    stream = stream + cache["head_out"][0].sum(1)
    assert torch.allclose(cache["resid"][1], stream, atol=1e-6)
    stream = stream + cache["head_out"][1].sum(1)
    assert torch.allclose(MODEL.unembed(stream), logits, atol=1e-5)


def test_removing_every_head_leaves_only_the_direct_path():
    everything = {(layer, h): "zero" for layer in range(2) for h in range(2)}
    direct = MODEL.unembed(MODEL.embed(TOKENS) + MODEL.position[:13])
    assert torch.allclose(MODEL(TOKENS, ablate=everything), direct, atol=1e-6)


def test_mean_ablation_makes_a_head_constant():
    cache = {}
    MODEL(TOKENS, ablate={(1, 0): "mean"}, cache=cache)
    out = cache["head_out"][1][:, 0]
    assert torch.allclose(out, out[0, 0].expand_as(out), atol=1e-6)
    assert not torch.allclose(MODEL(TOKENS, ablate={(1, 0): "mean"}), MODEL(TOKENS), atol=1e-4)
    with pytest.raises(ValueError):
        MODEL(TOKENS, ablate={(0, 0): "shuffle"})


def test_patching_a_head_with_its_own_output_changes_nothing():
    cache = {}
    base = MODEL(TOKENS, cache=cache)
    assert torch.allclose(MODEL(TOKENS, patch={(1, 1): cache["head_out"][1][:, 1]}), base, atol=1e-6)
    other = {}
    MODEL(data.repeated(5, 6, 12, G), cache=other)
    assert not torch.allclose(MODEL(TOKENS, patch={(1, 1): other["head_out"][1][:, 1]}), base, atol=1e-4)


def test_cutting_a_path_is_a_real_but_partial_intervention():
    base = MODEL(TOKENS)
    assert torch.allclose(MODEL(TOKENS, sever={}), base)
    for side in "QKV":
        assert not torch.allclose(MODEL(TOKENS, sever={0: side}), base, atol=1e-5)
    # hiding a first-layer head from queries, keys and values together equals removing it for the second layer only:
    # the head's direct contribution to the output is still there
    cache = {}
    MODEL(TOKENS, cache=cache)
    hidden = MODEL(TOKENS, sever={0: "QKV", 1: "QKV"})
    stream0 = MODEL.embed(TOKENS) + MODEL.position[:13]
    out1, _ = MODEL.attention[1].head_outputs(stream0)
    expected = MODEL.unembed(stream0 + cache["head_out"][0].sum(1) + out1.sum(1))
    assert torch.allclose(hidden, expected, atol=1e-5)


def test_parameter_count_and_save_load(tmp_path):
    per_layer = 2 * (3 * 32 * 16 + 16 * 32)
    assert MODEL.n_parameters() == 12 * 32 + 40 * 32 + 2 * per_layer + 32 * 12
    with_mlp = Transformer(Config(vocab=12, width=32, layers=2, heads=2, max_len=40, mlp=True))
    assert with_mlp.n_parameters() == MODEL.n_parameters() + 2 * (32 * 128 + 128 + 128 * 32 + 32)
    MODEL.save(tmp_path / "m.pt", note=1)
    again, blob = Transformer.load(tmp_path / "m.pt")
    assert blob["note"] == 1 and torch.equal(again(TOKENS), MODEL(TOKENS))
