# Induction Heads: Finding the In-Context Copying Circuit in an Attention-Only Transformer

**A two-layer transformer is trained to continue repeated sequences, then taken apart head by head. Attention scores, ablation, activation patching and path-cutting identify the circuit; the standard weight-based composition score fails to see it.**

![Cutting paths, patching heads, and the weight-based score](results/figures/fig3_causal.png)

Show a language model `… Mr Dursley … Mr D` and it will continue with `ursley`. It has not memorised the name; it found the earlier occurrence in its context and copied what came next. The mechanism, called an *induction head*, was the first non-trivial algorithm reverse-engineered inside a transformer (Elhage et al., 2021; Olsson et al., 2022), and it remains the standard worked example of mechanistic interpretability.

The published story has two parts: a first-layer head that marks every token with the identity of the token *before* it, and a second-layer head that, standing on token `A`, searches for positions marked "preceded by `A`", attends there, and copies. The second layer's keys read what the first layer wrote; this is *K-composition*.

This repository trains small models on a task that requires exactly this, and tests the story with interventions instead of pictures. The transformer, the hooks for removing, replacing and re-routing head outputs, and every measurement are written here.

PyTorch for tensors and autograd. About 900 lines including 22 tests. The largest model has 108,160 parameters and trains in under two minutes on a CPU.

| Question | Measured answer |
|---|---|
| Can one layer learn to copy from context? | No: loss 1.9 to 2.4 in three runs (guessing is 3.43). Two layers: 0.18 to 0.37 in five. |
| Is the circuit K-composition, as published? | Yes, causally. Hiding the first layer from the second layer's *keys* raises the loss from 0.27 to 3.30. Hiding it from queries or values: 0.29 and 0.40. |
| Does the standard composition score show that? | No. It reads 0.07 to 0.15 for every pair of heads and every kind of composition; unrelated matrices give 0.125. |
| Is there one induction head? | No. In all five runs every one of the four second-layer heads became one (scores 0.60 to 0.75). |
| Is there a clean previous-token head? | No. First-layer heads spread attention over the last four positions, with 27% to 35% on the previous one. |
| Is it a general algorithm? | No. Trained on blocks of 8 to 16 tokens, it fails on blocks of 4 (loss 3.2) and of 24 (4.3). |

Everything here is a toy: 31 token types, random sequences, no language.

---

## Contents

1. [Summary of findings](#1-summary-of-findings)
2. [Task and model](#2-task-and-model)
3. [The measurements](#3-the-measurements)
4. [Results](#4-results)
5. [What did not work](#5-what-did-not-work)
6. [Limitations](#6-limitations)
7. [Reproducing](#7-reproducing)
8. [Repository layout](#8-repository-layout)
9. [Testing](#9-testing)
10. [References](#10-references)

---

## 1. Summary of findings

| # | Finding | Section |
|---|---|---|
| 1 | **Depth is required.** One-layer models plateau at 1.9 to 2.4 and never get below half of guessing; every two-layer model does so by step 400 to 600. | §4.1 |
| 2 | **The loss falls in one sharp drop** between steps 300 and 800, while the second-layer heads' attention to the answer rises from 0.05 to 0.6. | §4.1 |
| 3 | **Every second-layer head is an induction head**: about 70% of its attention goes to the token after the earlier copy, 6% to the earlier copy itself, 0% to the previous token. | §4.2 |
| 4 | **The circuit is redundant.** Averaging out any single head raises the loss only to 0.25–0.59; patching a single second-layer head into a broken run restores 42% to 51%. | §4.2 |
| 5 | **K-composition is the mechanism, established by intervention**: across five runs, hiding the first layer from second-layer keys gives 3.13 to 3.48, statistically the same as guessing. | §4.3 |
| 6 | **The weight-based composition score does not detect it.** K, Q and V scores are all at the level of random matrices. Had I relied on it, I would have concluded there was no composition. | §4.3 |
| 7 | **"Previous-token head" is a loose description.** The first layer builds a blurred summary of the last few tokens. One head ignores recent tokens and looks at the start marker. | §4.2 |
| 8 | **The attention-score metric lags the behaviour.** At step 600 the task is 60% solved and the strongest previous-token score is 0.05. | §4.1 |
| 9 | **The model copies even when there is nothing to copy.** On sequences with no repetition its loss is 5.8, far worse than guessing: it confidently predicts a continuation that is not there. | §4.4 |
| 10 | **Outside the trained lengths it fails**, in both directions. A model trained on lengths 2 to 32 is acceptable everywhere (0.37 to 1.06) and worse at every length the narrow model was trained on. | §4.4 |
| 11 | **One head per layer is enough** (loss 0.16), and adding MLPs helps (0.08). | §4.5 |

---

## 2. Task and model

**Task.** A start marker, a block of random tokens, and the same block again:

    BOS  a b c d e f g h   a b c d e f g h

The model predicts each next token. In the first block nothing is predictable (best possible loss: `ln 31 = 3.43`). In the second block everything is, but only by looking back. Block length is drawn uniformly from 8 to 16 at every step, so no fixed offset works.

**Model.** Token and position embeddings, then attention layers that each add to a residual stream, then an unembedding. No layer norm and no MLPs by default, so the output is exactly a sum of terms, one per head, plus the direct path. Width 64, 4 heads per layer, 41,984 parameters with two layers. AdamW, 4,000 steps of 64 sequences.

**Hooks.** Every forward pass can:

- record each head's attention pattern and output;
- *ablate* a head (replace its output by zero or by its mean);
- *patch* a head (replace its output by the one from a different input);
- *sever a path*: hide a first-layer head's output from the queries, the keys or the values of the second layer, while everything else still sees it.

---

## 3. The measurements

| Measurement | Question it answers | Kind |
|---|---|---|
| Induction score | Does this head attend to the token after the earlier copy of the current token? | observational |
| Previous-token and duplicate scores | Does it attend one position back? To the earlier copy itself? | observational |
| Offset profile | How is a head's attention spread over nearby positions? | observational |
| Mean ablation | How much worse is the model without this head? | causal |
| Activation patching | Corrupt the first block so nothing can be copied; give one head its clean output back. How much performance returns? | causal |
| Path cutting | Hide the first layer from one input of the second layer. Which input matters? | causal |
| Composition score | `‖A B‖ / (‖A‖ ‖B‖)` between a first-layer head's output matrix and a second-layer head's query, key or value matrix | from weights only |
| Copying score | Fed a token's embedding, does a head's output raise that token's own logit? | from weights only |

Definitions in full: [`docs/DESIGN.md`](docs/DESIGN.md).

---

## 4. Results

Full tables: [`results/tables.md`](results/tables.md). Losses are on the second block, measured at block length 16.
