# 02 · Learning from examples vs learning from rewards

Slides: [02a AI opener](../../slides/02a-ai-opener.pdf) · [02b makemore](../../slides/02b-makemore.pdf) · [02c GridWorld](../../slides/02c-gridworld.pdf)

The session opens with a short history (Shannon's next-letter experiments, TD-Gammon, AlphaGo, Pluribus, o1), then compares two ways a model can learn.

- **makemore:** a bigram name generator, built twice. Counting gives a loss of 2.454, against 3.296 for uniform guessing. Gradient descent from zero weights rediscovers almost the same table (2.457).
- **GridWorld:** TD learning and Q-learning on a 3×4 grid. The learned policy reaches the goal in 5 moves every time, against 30% of the time for random moves. Paying +3 for the pit makes the same learner head straight for it, a worked example of a reward that pays for the wrong outcome.

The session closes by comparing the two failure modes, overfitting and reward hacking, and how each shows up in chat models and game-playing systems. The comparison sheets refer to a browser GridWorld demo with a slightly different setup from the coded one.

## Files
- `02-AI_Opener_Presenter_Notes.pdf`
- `02-makemore-presenter-notes.pdf`
- `02-Gridworld_Presenter_Notes.pdf`
- `02-makemore-vs-gridworld-table.pdf`: one-page comparison (learning signal, data, update, failure mode, scale)
- `02-makemore-vs-gridworld-notes.pdf`: discussion notes for the comparison
- `02-session1-recap.pdf`: recap of lesson 01 with a self-test
- `Makemore_Annotated.ipynb`: builds the bigram name generator by counting, scores it, then learns the same table with gradient descent in PyTorch · [Open in Colab](https://colab.research.google.com/github/adi-lanka/ai-tutoring-labs/blob/main/notes/02-examples-vs-rewards/Makemore_Annotated.ipynb)
- `Gridworld_TD_Annotated.ipynb`: TD learning and Q-learning on the 3×4 grid, ending with the pit that pays +3 · [Open in Colab](https://colab.research.google.com/github/adi-lanka/ai-tutoring-labs/blob/main/notes/02-examples-vs-rewards/Gridworld_TD_Annotated.ipynb)
