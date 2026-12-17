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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "results.json"))
    ap.add_argument("--checkpoint", default=str(ROOT / "results" / "checkpoints" / "two_layer.pt"))
    args = ap.parse_args()
    q = args.quick
    steps = 300 if q else 4000
    seeds = 1 if q else 5
    two = dict(layers=2, heads=4)
    base = dict(lengths=LENGTHS, log_every=max(50, steps // 40))
    jobs = [(f"two layers, seed {s}", two, dict(base, seed=s), steps, args.checkpoint if s == 0 else None) for s in range(seeds)]
    jobs += [(f"one layer, seed {s}", dict(layers=1, heads=4), dict(base, seed=s), steps, None) for s in range(1 if q else 3)]
    jobs += [("two layers with MLPs", dict(layers=2, heads=4, mlp=True), dict(base, seed=0), steps, None),
             ("wide lengths", two, dict(base, lengths=(2, 32), seed=0), steps, None),
             ("one head per layer", dict(layers=2, heads=1), dict(base, seed=0), steps, None),
             ("two heads per layer", dict(layers=2, heads=2), dict(base, seed=0), steps, None)]
    t0 = time.time()
    with Pool(2, initializer=_init) as pool:
        results = {}
        for name, result in pool.imap_unordered(_job, jobs):
            results[name] = result
            print(f"{name:24s} second-copy loss {result['second']:.3f}  ({time.time() - t0:.0f} s)", flush=True)
    res = {"vocab": VOCAB, "width": WIDTH, "lengths": list(LENGTHS), "probe_length": PROBE, "steps": steps, "chance": chance(VOCAB), "models": {k: results[k] for k, *_ in jobs}, "seconds": time.time() - t0}
    pathlib.Path(args.out).write_text(json.dumps(res))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
