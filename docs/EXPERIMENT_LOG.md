# Experiment log

## 1. First models

3,000 steps, width 64, 4 heads, vocabulary 32.

- Two layers: loss on the second block 3.05 at step 250, 0.98 at 750, 0.31 at 3,000. Guessing: 3.43.
- One layer: 2.43 at 3,000.
- Second-layer induction scores 0.62 to 0.69, all four heads.
- First-layer previous-token scores: 0.13, 0.11, 0.10, 0.06.
- K-composition scores: 0.13 to 0.15 everywhere.

The published circuit predicts a first-layer head with a previous-token score near 1 and a large K-composition score. Neither is there, and the model works.
