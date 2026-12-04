# 08 · Distilling a poker solver into a small neural network

Code and results: [solver-distillation/](../../solver-distillation/)

Overnight, TexasSolver solved 300 flops for one fixed spot (pot 50, stacks 200, one bet size, one raise, all-in). A small NumPy network then learned to predict the solver's action frequencies and was scored by KL divergence on whole flops it had never seen. In the session the student chose the levers (network size, amount of data, features, a pure-vs-mixed classifier) and predicted each result before running it.

The report includes work done after the session: a three-network ensemble, suit renaming and board-relative features, a one-shot sealed test, a list of what didn't help, and probes and steering on a model trained on raw cards only. Its limits: KL is not EV or exploitability, and the work covers one spot, flop and turn only.

## Files
- `Distilling_TexasSolver.pdf`: the full illustrated report
- `solver-setup.pdf`: the overnight solve setup
- `solver-plan.pdf`: plan, session arc and levers
- `solver-results.pdf`: one-pager on the overnight result
- `solver-prep.pdf`: preparation and session order
- `solver-notes.pdf`: presenter notes
- `distill-spine.pdf`: the argument: did the net learn cards, or copy a table?
- `ideas-brown.pdf`: six follow-up ideas
