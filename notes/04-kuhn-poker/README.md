# 04 · Kuhn poker: learning to bluff from regret

Slides: [04a Kuhn poker solver](../../slides/04a-kuhn-poker-solver.pdf) · [04b Kuhn CFR intro](../../slides/04b-kuhn-cfr-intro.pdf)

Lesson 03's question, asked of a player small enough to check exactly: Kuhn poker's whole strategy is 12 numbers. Regret matching first learns to exploit a rock-heavy rock-paper-scissors player, then settles at one third per throw in self-play. Two Kuhn spots are solved by hand from pot odds. A CFR solver with no poker knowledge then rediscovers Kuhn's 1950 solution, bluffs included, worth exactly −1/18 to the first player.

A brute-force best response shows the trade-off. The equilibrium can't be beaten, but it wins nothing from a typical under-bluffing player. An exploiter wins 1/8 chip a hand from that player but is itself exploitable. Equilibrium is a floor, not a weapon. The session closes on DeepStack, Libratus, Pluribus and reasoning models: progress follows what can be checked.

## Files
- `kuhn-cfr-outline.pdf`: argument and timed outline
- `kuhn-presenter-notes.pdf`: full presenter notes, with numbers from a reference notebook run
- `kuhn-cue-sheet.pdf`: timed cue sheet
- `Kuhn_CFR_Discussion_Presenter_Notes.pdf`: discussion notes (advantage and GRPO, multiple equilibria, interventions)
- `AKQ_Game_Basics_and_Sharp_Discussion.pdf`: handout on the AKQ toy game, the step before Kuhn
- `Phil_AI_Discussion_Questions.pdf`: ten big-picture AI questions for discussion
- `kuhn_poker_solver.ipynb`: regret matching on rock-paper-scissors, a CFR solver for Kuhn poker, and a perfect exploiter played against strategies set with sliders · [Open in Colab](https://colab.research.google.com/github/adi-lanka/ai-tutoring-labs/blob/main/notes/04-kuhn-poker/kuhn_poker_solver.ipynb)
