# 05 · Show your work: distilling worked steps into a small model

A notebook build session. A program writes worked solutions to 3-digit × 2-digit multiplication. Two identical 0.8M-parameter transformers train on its output: one sees only the answers, the other sees the working.

In prep runs (not the live session):
- Answers only: 8% correct on unseen problems. With the working: 86–93%, depending on the run.
- Most step errors were in the adding.
- Writing numbers ones-digit-first lifted the same model to 99–100%.
- When a wrong step was planted, the model followed it in 149 of 200 answers, so the working carries the answer rather than decorating it.
- Every model scored 0% on 3-digit × 3-digit problems, a format it never saw.

The second half maps this onto distilling a poker solver. The search is the teacher, the student copies full action frequencies rather than chosen actions, and the copy is graded by exploitability. That sets up lesson 08.

## Files
- `show-your-work-prep-notes.pdf`: the story, the argument and segment-by-segment notes
- `show-your-work-presenter-notes.pdf`: one-page run sheet
- `show-your-work-student-steps.pdf`: what the student runs in each part, with the predictions to make first
- `show-your-work-talk-sheet.pdf`: talk sheet for the distillation discussion
- `show_your_work.ipynb`: trains two small transformers on multiplication, answers only vs worked steps, and tests whether the model uses its working; pre-trained weights included for CPU runs · [Open in Colab](https://colab.research.google.com/github/adi-lanka/ai-tutoring-labs/blob/main/notes/05-show-your-work/show_your_work.ipynb)
