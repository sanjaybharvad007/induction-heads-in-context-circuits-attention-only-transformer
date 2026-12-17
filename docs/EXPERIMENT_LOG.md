# Experiment log

## 1. First models

3,000 steps, width 64, 4 heads, vocabulary 32.

- Two layers: loss on the second block 3.05 at step 250, 0.98 at 750, 0.31 at 3,000. Guessing: 3.43.
- One layer: 2.43 at 3,000.
- Second-layer induction scores 0.62 to 0.69, all four heads.
- First-layer previous-token scores: 0.13, 0.11, 0.10, 0.06.
- K-composition scores: 0.13 to 0.15 everywhere.

The published circuit predicts a first-layer head with a previous-token score near 1 and a large K-composition score. Neither is there, and the model works.

## 2. A different mechanism?

Hypothesis: first-layer heads find the earlier copy of the current token (duplicate-token heads) and the second layer uses that through its queries.

- Duplicate scores in layer 1: 0.00 to 0.02. No.
- Q-composition scores: 0.08 to 0.15. Flat too.

Weights and attention scores were not going to settle it. Added path cutting to the model.

- Hidden from queries: 0.42. From values: 0.45. From keys: **3.62**.

So it is K-composition after all; the first-layer heads implement "what came just before" loosely, and the composition score cannot see it.

## 3. Lengths

Trained on 8 to 16. Loss at length 4: 3.02; 8: 0.57; 16: 0.31; 20: 3.51; 24: 4.56.

## 4. Tests

22 written; one failed (the composition score of a constructed aligned pair was 0.25, and I had asserted more than twice the unaligned 0.14). The test suite took 597 seconds because another project's experiments were running; alone it takes 8.

## 5. Full run

272 seconds for 12 models at 4,000 steps.

- Two layers, five seeds: 0.18, 0.37, 0.22, 0.30, 0.30. Keys cut: 3.23, 3.48, 3.13, 3.28, 3.36.
- One layer, three seeds: 1.91, 2.35, 1.95.
- Previous-token scores are higher than in the 3,000-step smoke test (up to 0.35) and still rising at the end of training.
- No-repeat control: 5.8.
- Wide lengths (2 to 32): 0.37 to 1.06 at every length; 2,100 steps to pass half of guessing.
- One head per layer: 0.16. With MLPs: 0.08.

## Not done

- Relative or rotary position encodings.
- Finding the directions inside the key path that carry the signal.
- Eigenvalue analysis of the QK and OV circuits.
- Larger vocabularies or natural text.
