"""The task: a random sequence of tokens, then the same sequence again.

    BOS  a b c d ...  a b c d ...

The first copy is unpredictable. In the second copy every token can be read
off the first: find the previous occurrence of the current token and output
what followed it. A model that does this has learned to use its context.
"""
import torch

BOS = 0
