"""Train the models, take them apart, and write results/results.json.

    python3 experiments/run_all.py            # about eight minutes on two cores
    python3 experiments/run_all.py --quick    # about a minute, for CI
"""
import argparse
import json
import pathlib
import sys
import time
from multiprocessing import Pool

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from circuits import analysis, data  # noqa: E402
from circuits.model import Config, Transformer  # noqa: E402
from circuits.train import chance, losses, train  # noqa: E402

VOCAB, WIDTH, LENGTHS, PROBE = 32, 64, (8, 16), 16


def _init():
    torch.set_num_threads(1)


def probe_tokens(length=PROBE, n=512, seed=4242):
    return data.repeated(n, length, VOCAB, torch.Generator().manual_seed(seed))


def summarise(model, log):
    """Everything measured about one trained model."""
    tokens = probe_tokens()
    with torch.no_grad():
        first, second = (float(v) for v in losses(model, tokens, PROBE))
        control = float(losses(model, data.unrepeated(512, PROBE, VOCAB, torch.Generator().manual_seed(7)), PROBE)[1])
    half = chance(VOCAB) / 2
    out = {"first": first, "second": second, "control": control, "parameters": model.n_parameters(), "seconds": log[-1]["seconds"],
           "learned_at": next((e["step"] for e in log if e["second"] < half), None), "log": [[e["step"], e["second"], e.get("induction", 0.0), e.get("previous", 0.0)] for e in log],
           "scores": analysis.head_scores(model, tokens, PROBE), "ablation": analysis.ablation_effects(model, tokens, PROBE)}
    if model.config.layers == 2:
        out["path_cut"] = analysis.path_cut_effects(model, tokens, PROBE)
        out["composition"] = {kind: analysis.composition(model, kind) for kind in "KQV"}
        out["patching"] = analysis.patching_effects(model, tokens, PROBE, torch.Generator().manual_seed(8))
        out["profile"] = analysis.offset_profile(model, tokens, PROBE, layer=0)
        out["copying"] = [analysis.copying_score(model, 1, h) for h in range(model.config.heads)]
    return out


def _job(job):
    name, cfg_kw, train_kw, steps, save = job
    cfg = Config(vocab=VOCAB, width=WIDTH, max_len=80, **cfg_kw)
    model, log = train(cfg, steps, **train_kw)
    if save:
        model.save(save, log=log)
    result = summarise(model, log)
    if name == "wide lengths" or name.startswith("two layers, seed 0"):
        with torch.no_grad():
            result["by_length"] = {str(L): float(losses(model, probe_tokens(L, 256), L)[1]) for L in (3, 4, 6, 8, 12, 16, 20, 24, 32)}
            result["three_repeats"] = float(torch.nn.functional.cross_entropy(model(data.repeated(256, 12, VOCAB, torch.Generator().manual_seed(9), repeats=3))[:, 24:-1].reshape(-1, VOCAB),
                                                                                data.repeated(256, 12, VOCAB, torch.Generator().manual_seed(9), repeats=3)[:, 25:].reshape(-1)))
    return name, result
