# AI tutoring labs

One-on-one, hands-on AI labs I designed and taught for Phil Galfond, Oct–Nov 2026. Each session pairs a short deck with code we write, run and inspect together. The method throughout: predict what will happen, run it, inspect the result, then change one thing.

## Headline result: distilling a poker solver

We solved 300 flops with TexasSolver (129M decisions), trained neural networks to predict the solver's action frequencies, and scored them on 30 boards the models never saw in training.

| Model | KL to the solver on 30 unseen boards (lower is better) |
| --- | --- |
| Baseline that ignores the hand | 0.55 |
| One 128-unit MLP, 833K training rows | 0.26 |
| Ensemble of three 3×512 MLPs, 2.5M rows, richer features | 0.13 |

The ensemble beat the hand-blind baseline on all 30 boards.

**Checks**
- The test boards were sealed and scored once, after all tuning was done on separate validation boards.
- Every held-out board was compared with every training board under all 24 suit relabelings: no board appears twice in disguise.
- The best run reproduces from scratch, and its KL was recomputed outside the training script.

**Caveat.** The solver has its own noise floor: two solves of the same board differ by a KL of about 0.12. The model's total error looks close to that, but it isn't at the floor yet. Most of its remaining error is on decisions the solver plays almost purely, where the model scores 0.11 against solver noise of 0.04.

Code and full results: coming soon.

## Sessions

| # | Deck | What it covers |
| --- | --- | --- |
| 01 | [Computing foundations](slides/01-computing-foundations.pdf) | From a one-line rule (Rule 30) to logic gates and Turing machines, what evidence a test actually gives, why compute budgets bind, and a word-pair language model built in Python |

Topics across the labs: model fundamentals, distillation, tabular learning, evals, harnesses, and linear probes.

