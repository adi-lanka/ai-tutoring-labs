# 03 · Othello-GPT: reading and editing a model's internal board

Slides: [03-othello-gpt-intro.pdf](../../slides/03-othello-gpt-intro.pdf)

The question: a model plays well, so what does it know, and how would you check? The intro covers reading vs writing a model's internals (Golden Gate Claude as the example), node-locking in a poker solver as an intervention, and a simple geometric picture of probes and edits. The notebook loads Othello-GPT, a 25M-parameter model trained only on move lists.

In my run:
- About 99.9% of its top move picks were legal.
- A linear probe read 97.1% of board squares correctly, against 80.3% for a baseline reader that ignores flips.
- The board is stored as mine/theirs, not black/white (cosine similarity −0.99 between the two readings).
- Flipping one square inside the model moved its prediction off E7 (10.7% to 0) and onto C4 (0 to 10.8%).

## Files
- `03-othello-intro-outline.pdf`: slide-by-slide outline and speaker notes, with sources
- `03-othello-presenter-notes.pdf`: full presenter notes and likely questions
- `03-othello-cue-sheet.pdf`: timed cue sheet
- `03-othello-notebook-cues.pdf`: cell-by-cell notebook cues
- `03-othello-gpt-notebook-guide.pdf`: what each part of the notebook does, with questions and answers
- `othello_gpt.ipynb`: loads Othello-GPT, probes it for the board, and flips squares inside the model to see if its moves change · [Open in Colab](https://colab.research.google.com/github/adi-lanka/ai-tutoring-labs/blob/main/notes/03-othello-gpt/othello_gpt.ipynb)
