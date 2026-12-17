# Design

## Positions

A sequence is `BOS, s₁ … s_L, s₁ … s_L`: position 0 is the start marker, positions 1…L the first block, L+1…2L the second. The token at position `t` in the second block also occurred at `t − L`, and the token that followed it is at `t − L + 1`. Next-token predictions are correct-in-principle from position `L` (the last token of the first block, whose successor is `s₁`) to `2L − 1`.

## Model

    x₀ = embed(tokens) + position
    x₁ = x₀ + Σ_h head(1, h)(x₀)
    x₂ = x₁ + Σ_h head(2, h)(x₁)
    logits = unembed(x₂)

Each head has matrices `W_Q, W_K, W_V` (width × head width) and `W_O` (head width × width). Its attention from destination `t` to source `s` is `softmax_s((x_t W_Q)·(x_s W_K) / √head width)` over `s ≤ t`, and its output at `t` is `Σ_s attention(t, s) · x_s W_V W_O`.

Heads are stored with a leading head axis so that per-head outputs come out of one `einsum`.

## Recording and intervening

`forward(tokens, ablate, patch, cache, sever)`:

- `cache` receives, per layer, the residual stream going in, the attention patterns, and each head's output.
- `ablate[(layer, head)]` is `"zero"` or `"mean"` (the mean over batch and positions).
- `patch[(layer, head)]` is a tensor that replaces the head's output.
- `sever[first-layer head]` is a string of `Q`, `K`, `V`. For each letter, the second layer computes that input from the residual stream *minus* the listed heads' outputs. The heads' direct contribution to the logits is untouched.

## Scores from attention patterns

Over second-block destinations `t = L+1 … 2L−1`, the mean attention to:

- `t − L + 1`: **induction** (the answer);
- `t − 1`: **previous token**;
- `t − L`: **duplicate** (the earlier copy of the current token).

The **offset profile** of a head is its mean attention to `t, t−1, …, t−4`, to position 0, and to everything else.

## Causal measurements

- **Ablation**: second-block loss with one head mean-ablated.
- **Patching**: build a corrupted input by replacing the first block with different random tokens. Run the model on it, but with one head's output taken from the clean run. Score against the clean sequence's next tokens. Report `(corrupted − patched) / (corrupted − clean)`.
- **Path cutting**: second-block loss with all (or one) first-layer heads severed from Q, K or V.

## Scores from weights

- **Composition** (Elhage et al.): with `OV₁ = W_V W_O` of a first-layer head (width × width) and `R` the second-layer head's `W_K`, `W_Q` or `W_V`, the score is `‖OV₁ R‖_F / (‖OV₁‖_F ‖R‖_F)`. For unrelated matrices this is about `1/√width`.
- **Copying**: rows of `embed · W_V W_O · unembedᵀ` give, for each token attended to, the logits the head writes. The score is the share of tokens whose own logit is the largest.

## Training

Each step draws one block length uniformly from the range and a fresh batch of 64 sequences. The loss is the mean over all positions. Every 100 steps a fixed probe batch at the longest length gives the two block losses and the strongest induction and previous-token scores, so that the formation of the circuit can be plotted against the loss.
