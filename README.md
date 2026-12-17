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

### 4.1 Training

![Training](results/figures/fig1_training.png)

| Model | Runs | Final loss | Fell below half of guessing at step |
|---|---:|---|---|
| One layer, 4 heads | 3 | 1.91, 2.35, 1.95 | never |
| Two layers, 4 heads each | 5 | 0.18, 0.37, 0.22, 0.30, 0.30 | 600, 600, 600, 500, 600 |

- **One layer gets partway** (to about 2.0) by a positional guess: its heads put a quarter of their attention on the right position without being able to check which token is there.
- **Two layers go through a single transition.** Nothing happens for 300 steps; by step 800 most of the task is solved.
- **The first half stays unpredictable**, as it must: loss 3.6 to 3.9 there, slightly worse than the 3.43 of an honest uniform guess.

### 4.2 What each head does

![Heads](results/figures/fig2_heads.png)

Main model (seed 0):

| Head | Attention to the answer | To the previous token | Loss with it averaged out (intact: 0.18) | Restored by patching it | Copying score |
|---|---:|---:|---:|---:|---:|
| Layer 1, head 0 | 0.00 | 0.35 | 0.33 | 9% | – |
| Layer 1, head 1 | 0.00 | 0.33 | 0.38 | 10% | – |
| Layer 1, head 2 | 0.01 | 0.07 | 0.59 | 9% | – |
| Layer 1, head 3 | 0.00 | 0.27 | 0.25 | 8% | – |
| Layer 2, head 0 | 0.72 | 0.00 | 0.42 | 51% | 0.74 |
| Layer 2, head 1 | 0.70 | 0.00 | 0.46 | 48% | 0.68 |
| Layer 2, head 2 | 0.69 | 0.00 | 0.37 | 42% | 0.74 |
| Layer 2, head 3 | 0.70 | 0.00 | 0.36 | 42% | 0.77 |

- **Second layer: four interchangeable induction heads.** Each looks at the answer and, for 68% to 77% of tokens, its output directly raises the logit of the token it looked at. Because there are four, losing one costs little.
- **First layer: local context, not "the previous token".** Three heads spread attention as roughly 20% on the current token, 30% on the previous, 19% on the one before, 10% on the one before that. The fourth (head 2) puts 39% on the start marker and is the single most costly head to remove.
- **Patching confirms the direction of information flow**: with the first block corrupted the loss is 5.78; restoring one second-layer head's clean output recovers about half; restoring one first-layer head recovers a tenth.

### 4.3 Which path: three interventions against one weight statistic

The figure at the top. Loss when all first-layer heads are hidden from one input of the second layer:

| Run | Intact | Hidden from queries | Hidden from keys | Hidden from values |
|---|---:|---:|---:|---:|
| Seed 0 | 0.18 | 0.27 | **3.23** | 0.34 |
| Seed 1 | 0.37 | 0.29 | **3.48** | 0.52 |
| Seed 2 | 0.22 | 0.32 | **3.13** | 0.34 |
| Seed 3 | 0.30 | 0.29 | **3.28** | 0.37 |
| Seed 4 | 0.30 | 0.26 | **3.36** | 0.43 |
| One head per layer | 0.16 | 0.28 | **2.74** | 0.33 |
| With MLPs | 0.08 | 0.13 | **3.26** | 0.13 |

The second layer decides *where to look* by reading, on the key side, what the first layer wrote. Take that away and the model is back to guessing. The query side (the current token itself, straight from the embedding) and the value side (the token to copy, also straight from the embedding) do not need the first layer. This is the published circuit, in every run.

The weight-based composition score for the same model:

| Read by | Lowest pair | Highest pair | Unrelated matrices |
|---|---:|---:|---:|
| Keys | 0.11 | 0.15 | 0.125 |
| Queries | 0.07 | 0.14 | 0.125 |
| Values | 0.11 | 0.13 | 0.125 |

There is no signal. The score compares whole matrices by Frobenius norm; the circuit evidently uses a few directions among many, and four first-layer heads share the work. A unit test confirms the score *can* reach 0.25 when one head's key reads everything another writes, so the statistic is implemented correctly; it is simply not sensitive enough here. Only the interventions settle the question.

### 4.4 Is it an algorithm?

![Length](results/figures/fig4_length.png)

| Block length at test time | 3 | 4 | 6 | 8 | 12 | 16 | 20 | 24 | 32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Trained on 8 to 16 | 3.20 | 3.22 | 2.05 | 0.75 | 0.26 | 0.18 | 2.76 | 4.33 | 3.39 |
| Trained on 2 to 32 | 1.06 | 0.96 | 0.90 | 0.77 | 0.54 | 0.44 | 0.40 | 0.37 | 0.74 |

- **A true "find the earlier copy and continue" rule would work at any length.** The narrow model does not, on either side of its training range, and is already degraded at length 8, the edge of it.
- **Longer blocks fail partly for a mundane reason**: positions beyond 33 never occurred in training and their embeddings are untrained. Shorter blocks have no such excuse; the model has learned something tied to how far back the copy usually is.
- **Training on a wider range buys generality and costs accuracy**: with the same 4,000 steps the wide model is worse wherever the narrow one was trained (0.44 against 0.18 at length 16), and it took 2,100 steps instead of 600 to pass half of guessing.
- **Nothing to copy.** On sequences with no repetition the narrow model's loss on the second half is 5.8. It attends to wherever its rule points and predicts with confidence.
- **A third copy.** After two copies of a 12-token block, the narrow model's loss on the third is 2.18 (those positions are beyond its training range); the wide model's is 0.26.

### 4.5 How small can the circuit be?

| Model | Parameters | Loss | Strongest previous-token score |
|---|---:|---:|---:|
| 2 layers × 4 heads | 41,984 | 0.18 | 0.35 |
| 2 layers × 2 heads | 41,984 | 0.14 | 0.45 |
| 2 layers × 1 head | 41,984 | 0.16 | 0.37 |
| 2 layers × 4 heads, with MLPs | 108,160 | 0.08 | 0.31 |

One head per layer, the minimal form of the published circuit, is as good as four. Even with a single first-layer head, attention is not concentrated on the previous token (37%).

---

## 5. What did not work

- **The composition score.** I planned to present the K-composition matrix as the main evidence. It was flat. Path cutting was added because of that, and became the main result.
- **I expected a textbook previous-token head.** The first smoke test showed previous-token scores of 0.06 to 0.13 with the task already solved, and for a while I suspected a different mechanism (duplicate-token heads feeding the queries). The duplicate scores were 0.00 to 0.02 and cutting the query path did nothing, which ruled that out.
- **Length generalisation failed** in both directions, which I had expected only for longer sequences.
- **A unit test for the composition score assumed too much**: I asserted that an aligned reader would score more than twice an unaligned one. The largest possible value for a rank-16 writer and a 16-dimensional reader is 0.25, twice the random level and no more.
- **Running tests while another project's experiments were using both cores** made an 8-second test suite take 10 minutes. Nothing was wrong with either.

---

## 6. Limitations

- **A synthetic task designed to require induction.** In language models induction heads coexist with everything else and are found among hundreds of heads; nothing here shows how to find them there.
- **Tiny models** (at most 108,160 parameters), one width, one vocabulary size.
- **Learned absolute position embeddings.** Models with relative or rotary positions may form a cleaner previous-token head and generalise across lengths; not tested.
- **Path cutting is all-or-nothing per first-layer head.** It shows that the key path is necessary, not which directions within it carry the signal.
- **Mean ablation over the batch and positions** is one of several conventions; resample ablation might give different magnitudes.
- **The detailed head table is for one seed.** The path-cut result is replicated across five; individual head roles differ between seeds.
- **No analysis of the QK and OV matrices' eigenstructure**, which is how the original work characterises copying and matching.
- **The copying score is measured through the direct path only.**

---

## 7. Reproducing

Requirements: Python 3.10 or later, PyTorch (CPU), NumPy, Matplotlib, pytest.

```bash
pip install -r requirements.txt
python3 -m pytest -q                  # 22 tests, about 8 seconds
python3 examples/inspect_model.py     # uses the saved model; instant
python3 experiments/run_all.py        # trains 12 models and analyses them: about 5 minutes on two cores
python3 scripts/report.py
```

`--quick` trains for 300 steps in under a minute. Runs are seeded; exact numbers depend on the PyTorch version.

---

## 8. Repository layout

```
circuits/
  data.py       repeated sequences, a no-repeat control, corruption of the first block
  model.py      the transformer with per-head recording, ablation, patching and path cutting
  train.py      training with the loss split into the two blocks
  analysis.py   head scores, offset profiles, ablation, patching, path cutting, composition and copying scores
experiments/
  run_all.py    trains and analyses every model
scripts/
  report.py     figures and tables
examples/       load the model, watch it copy, cut the path
tests/          22 tests
results/
  checkpoints/two_layer.pt   the main model
  figures/, tables.md, results.json
docs/
  DESIGN.md          definitions and implementation notes
  EXPERIMENT_LOG.md  what was tried, in order
```

---

## 9. Testing

- **The model is the sum of its heads**: embeddings plus recorded head outputs reproduce the logits; removing every head leaves exactly the direct path.
- **No position sees the future**; attention patterns are causal probability distributions.
- **Interventions do what they say**: mean ablation makes a head's output constant; patching a head with its own output changes nothing and with another input's output does; cutting no path changes nothing; hiding the first layer from queries, keys and values together equals removing it for the second layer only.
- **Scores recognise hand-built heads**: attention patterns constructed to point at the answer, the previous token, or the earlier copy each score 1.0 on their own measure and 0.0 on the other two.
- **Composition score**: about `1/√width` for random matrices; 0.25 for a constructed aligned pair.
- **Copying score**: 1.0 for an identity circuit, 0.0 for its negative.
- **A trained two-layer model** copies, cannot predict the first block, depends on its context (patching), and fails on the no-repeat control.

---

## 10. References

- Elhage, Nanda, Olsson, Henighan, Joseph, Mann, Askell, Bai, Chen, Conerly, DasSarma, Dragan, Ganguli, Hatfield-Dodds, Hernandez, Jones, Kernion, Lovitt, Ndousse, Amodei, Brown, Clark, Kaplan, McCandlish, Olah. *A Mathematical Framework for Transformer Circuits.* Transformer Circuits Thread, 2021.
- Olsson, Elhage, Nanda, Joseph, DasSarma, Henighan, Mann, Askell, Bai, Chen, et al. *In-context Learning and Induction Heads.* Transformer Circuits Thread, 2022.
- Wang, Variengien, Conmy, Shlegeris, Steinhardt. *Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 Small.* ICLR 2023. (Path patching.)
- Meng, Bau, Andonian, Belinkov. *Locating and Editing Factual Associations in GPT.* NeurIPS 2022. (Activation patching.)
- Reddy. *The Mechanistic Basis of Data Dependence and Abrupt Learning in an In-Context Classification Task.* ICLR 2024.
- Singh, Moskovitz, Hill, Chan, Saxe. *What Needs to Go Right for an Induction Head? A Mechanistic Study of In-Context Learning Circuits and Their Formation.* ICML 2024.
- Vaswani et al. *Attention Is All You Need.* NeurIPS 2017.

## Licence

MIT. See [LICENSE](LICENSE).
