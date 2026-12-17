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
