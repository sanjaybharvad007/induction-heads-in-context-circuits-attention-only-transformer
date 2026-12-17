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
