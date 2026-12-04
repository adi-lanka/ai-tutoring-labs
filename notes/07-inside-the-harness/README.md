# 07 · Inside the harness: tracing and evaluating an AI agent

A Claude Agent SDK agent writes short stock reports, and Arize AX traces every step. The session was planned in eight parts:

1. Setup and a batch of pre-run queries
2. Write a four-line spec of a good report
3. Trace failures back to the search, research or writing step
4. Two people independently label 8 reports
5. A code check
6. Two LLM judges: correctness (which can't know 2026 numbers) vs faithfulness to the agent's own research
7. The student writes his own rubric and grades it against his labels
8. A prompt contest scored by three judges: you fix what you measure

What happened: the live session got as far as labelling. I ran parts 4–6 the next day on my own, after removing 45 duplicate traces. Parts 7–8 weren't run.

Comparison figures quoted in the part pages come from the outside talk the notebook was adapted from, not from our runs.

## Files
- `harness-session-setup.pdf`: setup the night before
- `harness-cue-sheet.pdf`: 90-minute cue sheet
- `spec-one-pager.pdf`: writing the spec
- `part3-detective.pdf`: tracing where a failure entered
- `part4-judge.pdf`: two humans label reports
- `part5-code-eval.pdf`: a code check
- `part6-judges.pdf`: correctness vs faithfulness judges
- `part7-rubric.pdf`: writing a judge for your own spec
- `part8-contest.pdf`: the prompt contest
- `arize-moments.pdf`: which Arize views are worth opening
- `harness-4-8.pdf`: one-pager for parts 4–8
- `inside_the_harness.ipynb`: the session notebook: a Claude Agent SDK stock-report agent traced in Arize AX, then human labels, a code eval, LLM judges and the prompt contest; needs Anthropic and Arize keys · [Open in Colab](https://colab.research.google.com/github/adi-lanka/ai-tutoring-labs/blob/main/notes/07-inside-the-harness/inside_the_harness.ipynb)
