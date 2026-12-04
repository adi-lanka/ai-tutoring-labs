# AI tutoring labs

One-on-one, hands-on AI labs I designed and taught for Phil Galfond, Oct–Nov 2026. Each session pairs a short deck with code we write, run and inspect together. The method throughout: predict what will happen, run it, inspect the result, then change one thing.

## Headline result: distilling a poker solver

We solved 300 flops with TexasSolver (129M decisions), trained neural networks to predict the solver's action frequencies, and scored them on 30 boards the models never saw in training.

| Model | KL to the solver on 30 unseen boards (lower is better) |
| --- | --- |
| Baseline that ignores the hand | 0.55 |
| One 128-unit MLP, 833K training rows | 0.26 |
| Ensemble of three 3×512 MLPs, 2.5M rows, richer features | 0.13 |

Test KL on the 30 held-out boards. The baseline (0.55) and 128-unit MLP (0.26) were scored while I was still tuning; only the final ensemble (0.13) was a one-shot sealed test.

The ensemble beat the hand-blind baseline on all 30 boards.

**Checks**
- The final ensemble was chosen on separate validation boards, then scored once on the sealed test boards.
- Every held-out board was compared with every training board under all 24 suit relabelings: no board appears twice in disguise.
- The best run reproduces from scratch, and its KL was recomputed outside the training script.

**Caveat.** The solver has its own noise floor: two solves of the same board differ by a KL of about 0.12. The model's total error looks close to that, but it isn't at the floor yet. Most of its remaining error is on decisions the solver plays almost purely, where the model scores 0.11 against solver noise of 0.04.

Code and full results: [solver-distillation/](solver-distillation/).

## Sessions

| # | Deck | What it covers |
| --- | --- | --- |
| 01 | [Computing foundations](slides/01-computing-foundations.pdf) | From a one-line rule (Rule 30) to logic gates and Turing machines, what evidence a test actually gives, why compute budgets bind, and a word-pair language model built in Python |
| 02a | [Where does structure come from?](slides/02a-ai-opener.pdf) | Rules we write vs. models fitted to examples vs. behaviour that emerges from feedback, starting from Shannon's 1948 next-letter experiments |
| 02b | [Makemore](slides/02b-makemore.pdf) | A character-level bigram model of names in PyTorch: counts, probabilities, loss, gradients and sampling |
| 02c | [Gridworld](slides/02c-gridworld.pdf) | Q-learning: how a move that pays nothing now gets its value from what it leads to |
| 03 | [Othello-GPT](slides/03-othello-gpt-intro.pdf) | Interpretability: probing a 25M-parameter model for the board it was never shown, and editing it to test the finding |
| 04a | [Kuhn poker solver](slides/04a-kuhn-poker-solver.pdf) | Regret matching and counterfactual regret minimisation: a program that learns to bluff from the payoffs alone |
| 04b | [Kuhn CFR intro](slides/04b-kuhn-cfr-intro.pdf) | Why learning can discover strategies nobody specified, and how Kuhn poker allows an exact check |

Topics across the labs: model fundamentals, distillation, tabular learning, evals, harnesses, and linear probes.

