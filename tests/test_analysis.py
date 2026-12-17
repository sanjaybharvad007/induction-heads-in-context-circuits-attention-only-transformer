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


def test_offset_profile_sums_to_one_and_finds_the_offset():
    tokens = torch.zeros(1, 2 * LENGTH + 1, dtype=torch.long)
    prof = analysis.offset_profile(Fake([one_hot_pattern(lambda t: t - 2)]), tokens, LENGTH)[0]
    assert prof[2] == pytest.approx(1.0) and sum(prof) == pytest.approx(1.0) and len(prof) == 7
    start = analysis.offset_profile(Fake([one_hot_pattern(lambda t: 0)]), tokens, LENGTH)[0]
    assert start[5] == pytest.approx(1.0)


def test_strongest_picks_the_largest_entry():
    assert analysis.strongest([[0.1, 0.2], [0.9, 0.3]]) == (1, 0, 0.9)


def test_composition_of_unrelated_matrices_is_about_one_over_root_width():
    model = Transformer(Config(vocab=VOCAB, width=64, layers=2, heads=4), seed=0)
    for kind in "KQV":
        values = torch.tensor(analysis.composition(model, kind))
        assert values.shape == (4, 4) and values.mean() == pytest.approx(1 / math.sqrt(64), rel=0.25)


def test_composition_is_high_when_the_reader_is_aligned_with_the_writer():
    model = Transformer(Config(vocab=VOCAB, width=64, layers=2, heads=4), seed=0)
    with torch.no_grad():
        ov = model.attention[0].W_V[0] @ model.attention[0].W_O[0]
        u = torch.linalg.svd(ov)[2][:16].T                         # the directions head 0 writes most strongly
        model.attention[1].W_K[2].copy_(u)
    k = analysis.composition(model, "K")
    assert k[0][2] > 1.5 * max(k[0][0], k[0][1], k[0][3]) and k[0][2] > 1.5 * k[1][2]
    assert k[0][2] == pytest.approx(0.25, abs=0.03)              # a rank-16 writer read in full by a 16-dimensional key: 1 / sqrt(16)


def test_copying_score_extremes():
    model = Transformer(Config(vocab=VOCAB, width=VOCAB, layers=1, heads=1), seed=0)
    with torch.no_grad():
        model.embed.weight.copy_(torch.eye(VOCAB))
        model.unembed.weight.copy_(torch.eye(VOCAB))
        model.attention[0].W_V[0].copy_(torch.eye(VOCAB))
        model.attention[0].W_O[0].copy_(torch.eye(VOCAB))
    assert analysis.copying_score(model, 0, 0) == 1.0
    with torch.no_grad():
        model.attention[0].W_O[0].copy_(-torch.eye(VOCAB))
    assert analysis.copying_score(model, 0, 0) == 0.0


def test_chance_level():
    assert chance(32) == pytest.approx(math.log(31))
    model = Transformer(Config(vocab=VOCAB, width=32, layers=2, heads=2), seed=0)
    tokens = data.repeated(64, LENGTH, VOCAB, torch.Generator().manual_seed(0))
    with torch.no_grad():
        first, second = losses(model, tokens, LENGTH)
    assert float(first) == pytest.approx(chance(VOCAB), rel=0.25) and float(second) == pytest.approx(chance(VOCAB), rel=0.25)


@pytest.fixture(scope="module")
def trained():
    model, log = train(Config(vocab=VOCAB, width=32, layers=2, heads=2, max_len=32), 1500, lengths=(5, 8), log_every=500)
    return model, log


def test_two_layers_learn_to_copy_and_the_first_copy_stays_unpredictable(trained):
    model, log = trained
    assert log[-1]["second"] < 0.5 * chance(VOCAB) and log[-1]["first"] > 0.9 * chance(VOCAB)
    assert log[-1]["induction"] > 0.3 and [e["step"] for e in log] == [500, 1000, 1500]


def test_the_trained_model_depends_on_its_context(trained):
    model, _ = trained
    g = torch.Generator().manual_seed(3)
    tokens = data.repeated(128, 8, VOCAB, g)
    patch = analysis.patching_effects(model, tokens, 8, g)
    assert patch["corrupted"] > 2 * patch["clean"]                 # without the first copy it cannot answer
    best = analysis.strongest(patch["restored"])
    assert best[0] == 1 and best[2] > 0.2                          # a second-layer head carries the answer
    control = data.unrepeated(128, 8, VOCAB, g)
    assert float(losses(model, control, 8)[1]) > 0.9 * chance(VOCAB)


def test_ablation_and_path_cut_tables_have_the_right_shape(trained):
    model, _ = trained
    tokens = data.repeated(64, 8, VOCAB, torch.Generator().manual_seed(4))
    ab = analysis.ablation_effects(model, tokens, 8)
    assert len(ab["heads"]) == 2 and len(ab["heads"][0]) == 2 and max(max(r) for r in ab["heads"]) > ab["baseline"]
    cut = analysis.path_cut_effects(model, tokens, 8)
    assert set(cut) == {"baseline", "Q", "K", "V"} and len(cut["K"]["each"]) == 2
    assert cut["baseline"] == pytest.approx(ab["baseline"])
