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
