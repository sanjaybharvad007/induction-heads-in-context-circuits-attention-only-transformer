"""The task: a random sequence of tokens, then the same sequence again.

    BOS  a b c d ...  a b c d ...

The first copy is unpredictable. In the second copy every token can be read
off the first: find the previous occurrence of the current token and output
what followed it. A model that does this has learned to use its context.
"""
import torch

BOS = 0


def repeated(batch: int, length: int, vocab: int, generator, repeats: int = 2):
    """(batch, 1 + repeats * length) token ids. Tokens 1..vocab-1 are drawn at random; 0 is the start marker."""
    block = torch.randint(1, vocab, (batch, length), generator=generator)
    return torch.cat([torch.full((batch, 1), BOS)] + [block] * repeats, dim=1)


def unrepeated(batch: int, length: int, vocab: int, generator):
    """The same shape as repeated(), with nothing to copy: a control."""
    return torch.cat([torch.full((batch, 1), BOS), torch.randint(1, vocab, (batch, 2 * length), generator=generator)], dim=1)


def corrupt_first_copy(tokens, length: int, vocab: int, generator):
    """Replace the first copy with different random tokens, leaving the second copy unchanged.
    The answers are no longer available in the context."""
    out = tokens.clone()
    out[:, 1:1 + length] = torch.randint(1, vocab, (len(tokens), length), generator=generator)
    return out


def second_copy_positions(length: int):
    """Positions whose *next* token is predictable: the last token of the first copy through the second-to-last of the second."""
    return slice(length, 2 * length)
