# 01 · Computing foundations

Slides: [01-computing-foundations.pdf](../../slides/01-computing-foundations.pdf)

The question behind the session: when a machine produces something impressive, which parts did we specify, which came from examples, and which came from running it? The talk moves from Rule 30 (a one-line rule that draws a complex pattern) through NAND gates, Turing machines and universality, to the halting problem, what a passing test actually proves, and how search cost grows. The hands-on half builds a word-pair (bigram) text generator in Python. It counts which words follow "the", treats repeated pairs as evidence, then changes the data, context and sampling one at a time.

## Files
- `01-Computing_Foundations_Presenter_Notes.pdf`: presenter guide for the deck, including two optional slides (halting proof, greedy vs sampling)
- `01-Tuesday_Computing_Narrative_Brief.pdf`: section-by-section narrative with hooks and timings
- `python_fundamentals.ipynb`: Python basics through poker examples: values, decisions, text and lists, loops, functions and dictionaries, ending on the way to the bigram model · [Open in Colab](https://colab.research.google.com/github/adi-lanka/ai-tutoring-labs/blob/main/notes/01-computing-foundations/python_fundamentals.ipynb)
- `bigram.ipynb`: the word-pair text model from the session: counts which words follow which, turns counts into probabilities, writes sentences greedily and by sampling, then retrains on Shakespeare and your own text · [Open in Colab](https://colab.research.google.com/github/adi-lanka/ai-tutoring-labs/blob/main/notes/01-computing-foundations/bigram.ipynb)
