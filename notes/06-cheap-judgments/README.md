# 06 · Cheap judgments: evaluating a decision model

A notebook session on evaluating Jev, a decision model that takes a situation and returns a probability for each of a fixed set of options. The test set is 60 support tickets: 40 to work with and 20 held back until the end. The session climbs three questions:

1. **Does it pick right?** Accuracy against a hand-written label sheet, rerunning vs resampling, and how wide the error bar is at small sample sizes (about ±20 points at 15 tickets).
2. **Can you trust its number?** Calibration, Brier score against a base-rate baseline, and a temperature setting that changes confidence without changing any answer.
3. **Should you let it act?** A cost-based automation threshold that works like pot odds, plus a test on off-topic inputs.

It ends with the student freezing his settings, predicting the score, and opening the held-out 20 once.

Speed, cost and benchmark figures in the intro are the vendor's or third parties' claims, not my measurements.

## Files
- `jev-evals-intro.pdf`: the opening talk
- `lesson-arc.pdf`: the six ideas under the lesson, plus five questions to ask of any AI claim
- `notebook-arc.pdf`: the notebook in six steps
- `cheap-judgments-one-pager.pdf`: what the student does and should see at each point
- `cheap-judgments-cue-sheet.pdf`: timed cue sheet with setup checklist
- `cheap-judgments-presenter-notes.pdf`: the story, the ideas to leave with, and likely questions
- `cheap_judgments.ipynb`: evaluates the Jev decision model on 60 support tickets: accuracy, calibration, a cost-based threshold, and a final look at the 20 held-out tickets; needs an OpenRouter key · [Open in Colab](https://colab.research.google.com/github/adi-lanka/ai-tutoring-labs/blob/main/notes/06-cheap-judgments/cheap_judgments.ipynb)
- `jev_smoke_test.ipynb`: one request to check that an OpenRouter key and the Jev endpoint work · [Open in Colab](https://colab.research.google.com/github/adi-lanka/ai-tutoring-labs/blob/main/notes/06-cheap-judgments/jev_smoke_test.ipynb)
