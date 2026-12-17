"""Load the trained model, watch it copy, then break it by cutting one path.

    python3 examples/inspect_model.py
"""
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from circuits import analysis, data  # noqa: E402
from circuits.model import Transformer  # noqa: E402
from circuits.train import chance, losses  # noqa: E402

model, _ = Transformer.load(ROOT / "results" / "checkpoints" / "two_layer.pt")
g = torch.Generator().manual_seed(1)
tokens = data.repeated(1, 12, model.config.vocab, g)
with torch.no_grad():
    guess = model(tokens).argmax(dim=-1)[0]
print("input :", " ".join(f"{t:2d}" for t in tokens[0, 1:].tolist()))
print("guess :", " ".join(f"{t:2d}" for t in guess[:-1].tolist()))
right = (guess[12:-1] == tokens[0, 13:]).float().mean()
print(f"\nIn the second half (after the 12th token) the model predicts the next token correctly {100 * right:.0f}% of the time.")
print("In the first half it cannot: those tokens are random.\n")

batch = data.repeated(512, 16, model.config.vocab, g)
cut = analysis.path_cut_effects(model, batch, 16)
print(f"guessing would give a loss of {chance(model.config.vocab):.2f}")
print(f"intact model                                   {cut['baseline']:.2f}")
print(f"first layer hidden from second-layer queries   {cut['Q']['all']:.2f}")
print(f"first layer hidden from second-layer values    {cut['V']['all']:.2f}")
print(f"first layer hidden from second-layer keys      {cut['K']['all']:.2f}   <- the path the circuit uses")
