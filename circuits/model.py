"""An attention-only transformer with every head exposed.

No layer norm and (by default) no MLP, as in "A Mathematical Framework for
Transformer Circuits": each head reads from the residual stream and adds its
output back, so the model is a sum of paths that can be measured one by one.

Every forward pass can record what each head did, and can replace a head's
output with zeros, its average, or its output on a different input.
"""
import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
