"""Measurements that identify what each attention head does."""
import torch

from . import data


@torch.no_grad()
def head_scores(model, tokens, length: int) -> dict:
    """For every head, the average attention it pays, from positions in the second copy, to three places:

    induction: the token *after* the previous occurrence of the current token (the answer).
    previous:  the token immediately before the current one.
    duplicate: the previous occurrence of the current token itself.

    Each is a list [layer][head] of numbers in [0, 1].
    """
    cache = {}
    model(tokens, cache=cache)
    dest = torch.arange(length + 1, 2 * length)                  # second-copy positions that have an answer after their twin
    out = {"induction": [], "previous": [], "duplicate": []}
    for pattern in cache["pattern"]:
        out["induction"].append(pattern[:, :, dest, dest - length + 1].mean(dim=(0, 2)).tolist())
        out["previous"].append(pattern[:, :, dest, dest - 1].mean(dim=(0, 2)).tolist())
        out["duplicate"].append(pattern[:, :, dest, dest - length].mean(dim=(0, 2)).tolist())
    return out


@torch.no_grad()
def offset_profile(model, tokens, length: int, layer: int = 0, max_offset: int = 4) -> list:
    """Where a layer's heads look relative to the current position, averaged over
    second-copy positions. For each head: attention to offsets 0, -1, ..., -max_offset,
    then to the start marker, then to everything else."""
    cache = {}
    model(tokens, cache=cache)
    pattern = cache["pattern"][layer]
    dest = torch.arange(length + 1, 2 * length)
    out = []
    for h in range(pattern.shape[1]):
        near = [float(pattern[:, h, dest, dest - k].mean()) for k in range(max_offset + 1)]
        start = float(pattern[:, h, dest, 0].mean())
        out.append(near + [start, max(0.0, 1.0 - sum(near) - start)])
    return out


@torch.no_grad()
def path_cut_effects(model, tokens, length: int) -> dict:
    """Loss on the second copy when first-layer heads are hidden from the second
    layer's queries, keys or values. This is a causal test of composition: if
    hiding a head from the keys breaks the model, the second layer was reading
    that head's output to decide where to look."""
    from .train import losses
    heads = range(model.config.heads)
    out = {"baseline": float(losses(model, tokens, length)[1])}
    for side in "QKV":
        out[side] = {"all": float(losses(model, tokens, length, sever={h: side for h in heads})[1]),
                     "each": [float(losses(model, tokens, length, sever={h: side})[1]) for h in heads]}
    return out


@torch.no_grad()
def ablation_effects(model, tokens, length: int, how: str = "mean") -> dict:
    """Loss on the second copy with each head removed in turn. Returns {"baseline": x, "heads": [layer][head]}."""
    from .train import losses
    base = float(losses(model, tokens, length)[1])
    heads = [[float(losses(model, tokens, length, ablate={(layer, h): how})[1]) for h in range(model.config.heads)] for layer in range(model.config.layers)]
    return {"baseline": base, "heads": heads}


@torch.no_grad()
def patching_effects(model, tokens, length: int, generator) -> dict:
    """Activation patching. Run the model on a corrupted input (first copy replaced,
    so nothing can be copied), but give one head its output from the clean run.
    Reports how much of the lost performance each head restores:
    0 = none, 1 = all of it."""
    from .train import losses
    corrupted = data.corrupt_first_copy(tokens, length, model.config.vocab, generator)
    clean_cache = {}
    model(tokens, cache=clean_cache)

    def loss_on_truth(inputs, **kw):                              # always scored against the clean sequence's next tokens
        logits = model(inputs, **kw)
        ce = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1), reduction="none").view(len(tokens), -1)
        return float(ce[:, data.second_copy_positions(length)].mean())

    clean, broken = loss_on_truth(tokens), loss_on_truth(corrupted)
    restored = [[(broken - loss_on_truth(corrupted, patch={(layer, h): clean_cache["head_out"][layer][:, h]})) / (broken - clean)
                 for h in range(model.config.heads)] for layer in range(model.config.layers)]
    return {"clean": clean, "corrupted": broken, "restored": restored}


@torch.no_grad()
def composition(model, kind: str = "K") -> list:
    """How strongly each layer-2 head reads what each layer-1 head wrote
    (Elhage et al., 2021). For K-composition the layer-2 head's *key* reads the
    earlier head's output; for Q its query; for V its value.

    Returns [layer-1 head][layer-2 head]: ||A B|| / (||A|| ||B||), which is
    about 1 / sqrt(width) for unrelated matrices.
    """
    first, second = model.attention[0], model.attention[1]
    out = []
    for h1 in range(first.heads):
        ov1 = first.W_V[h1] @ first.W_O[h1]                       # width x width: what head h1 writes, as a function of what it reads
        row = []
        for h2 in range(second.heads):
            reader = {"K": second.W_K[h2], "Q": second.W_Q[h2], "V": second.W_V[h2]}[kind]      # width x head_width
            row.append(float((ov1 @ reader).norm() / (ov1.norm() * reader.norm())))
        out.append(row)
    return out


@torch.no_grad()
def copying_score(model, layer: int, head: int) -> float:
    """Does the head's output, when it attends to a token, raise the logit of that
    same token? Share of tokens for which the token itself is the top prediction
    of unembed(OV(embed(token)))."""
    attn = model.attention[layer]
    ov = model.embed.weight @ attn.W_V[head] @ attn.W_O[head]     # (vocab, width)
    logits = model.unembed(ov)[1:, 1:]                            # ordinary tokens only
    return float((logits.argmax(dim=1) == torch.arange(len(logits))).float().mean())


def strongest(scores):
    """(layer, head, value) of the largest entry of a [layer][head] table."""
    best = max(((v, layer, h) for layer, row in enumerate(scores) for h, v in enumerate(row)))
    return best[1], best[2], best[0]
