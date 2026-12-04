# Solver distillation

## Goal

Train a small neural network to imitate a poker solver. We solved 300 random flops with [TexasSolver](https://github.com/bupticybee/TexasSolver), turned every decision into a training row (cards, action line, player, and the solver's action frequencies), and trained MLPs to predict those frequencies. The question: does the model learn poker, or does it memorise boards? It is scored on 30 boards it never saw, with KL(solver ‖ model) as the main metric (lower is better).

## How to run

Requires Python 3 with `numpy`, `pandas` and `torch`, plus a compiled TexasSolver `console_solver`.

```bash
# 1. Pick boards and solve them unattended (writes rows/<board>.csv.gz, one file per board)
python3 make_board_lists.py --flops 300
caffeinate -i python3 solve_boards.py --solver ~/TexasSolver/install/console_solver \
    --boards boards_flop_long.txt --out rows

# 2. Sample a training file from all boards
python3 presample.py rows 10000 sample_10k.csv.gz

# 3. Train and score: 30 test boards hidden, 20 validation boards for tuning
python3 train.py sample_10k.csv.gz --holdout boards:30 --val 20 --features rel --size large \
    --canon --board_tex --line_feats --ensemble 3

# Experiments on the fixed split, with test numbers kept sealed
python3 run_exp.py "bigger model" 0.24 --size medium
```

Other tools: `parse_dump.py` (solver JSON dump to rows), `compare_solves.py` (the solver's own noise floor), `probe.py` (linear probes on hidden layers), `grid.py`, `grid_boards.py` and `hand_charts.py` (strategy charts), `peek.py` (inspect a dump).

Solver dumps and row files are several GB and are not included.

## Results

From [`results/results.csv`](results/results.csv), one row per trained model. Development runs show validation KL (20 validation boards). Test KL is on the 30 held-out boards.

**Only the final ensemble was a one-shot sealed test.** Run 18 was chosen on validation KL, then scored once on the test boards; run 19 retrains it from scratch to confirm it reproduces. Runs 1 and 3 (marked †) were scored on the same test boards while I was still tuning. For the other runs, `run_exp.py` logged test KL without printing it, and it is not shown. Runs 1, 2 and 5 predate the validation split; runs 2 and 5 hold out cards on a single board. The hand-blind baselines score about 0.55 on both validation and test.

| # | Hold-out | Options | Features | Model | Params | Train rows | Val KL | Test KL | Test top-1 |
|--:|---|---|---|---|--:|--:|--:|--:|--:|
| 1 | 30 unseen boards | – | all | small | 22,663 | 900,007 | – | 0.2561 † | 0.832 |
| 2 | 2 cards per bucket, 1 board | – | all | small | 13,831 | 345,287 | – | – | – |
| 3 | 30 unseen boards | – | all | small | 22,663 | 832,995 | 0.2547 | 0.2605 † | 0.829 |
| 4 | 30 unseen boards | – | all | medium | 111,111 | 832,995 | 0.2205 | – | – |
| 5 | 2 cards per bucket, 1 board | – | all | small | 13,831 | 345,287 | – | – | – |
| 6 | 30 unseen boards | canon | all | medium | 111,111 | 832,995 | 0.2037 | – | – |
| 7 | 30 unseen boards | canon | all | large | 615,943 | 832,995 | 0.1949 | – | – |
| 8 | 30 unseen boards | canon:full | all | large | 615,943 | 832,995 | 0.1951 | – | – |
| 9 | 30 unseen boards | canon, iso_targets | all | large | 615,943 | 832,995 | 0.1946 | – | – |
| 10 | 30 unseen boards | canon | rel | large | 632,839 | 832,995 | 0.1739 | – | – |
| 11 | 30 unseen boards | canon, board_tex | all | large | 625,671 | 832,995 | 0.1893 | – | – |
| 12 | 30 unseen boards | canon, line_feats | all | large | 621,575 | 832,995 | 0.1906 | – | – |
| 13 | 30 unseen boards | augment:1 | all | medium | 111,111 | 1,665,990 | 0.1876 | – | – |
| 14 | 30 unseen boards | canon, board_tex, line_feats | rel | large | 648,199 | 832,995 | 0.1668 | – | – |
| 15 | 30 unseen boards | canon, board_tex, line_feats | rel | large ×3 ensemble | 1,944,597 | 832,995 | 0.1516 | – | – |
| 16 | 30 unseen boards | canon, board_tex, line_feats | rel | large | 648,199 | 2,500,000 | 0.1410 | – | – |
| 17 | 30 unseen boards | canon, board_tex, line_feats, 12 epochs | rel | large | 648,199 | 2,500,000 | 0.1481 | – | – |
| 18 | 30 unseen boards | canon, board_tex, line_feats | rel | large ×3 ensemble | 1,944,597 | 2,500,000 | 0.1240 | **0.1319** | 0.902 |
| 19 | 30 unseen boards | canon, board_tex, line_feats (rerun from scratch) | rel | large ×3 ensemble | 1,944,597 | 2,500,000 | 0.1240 | **0.1319** | 0.902 |

Best model: an ensemble of three 3×512 MLPs on 2.5M rows, test KL **0.132** on 30 unseen boards, against 0.545 for the hand-blind baseline (scored during tuning). Two solves of the same board differ by a KL of about 0.12 ([`teacher_noise.csv`](results/teacher_noise.csv)), so the solver itself is noisy. Most of the model's remaining error is on decisions the solver plays almost purely. Sanity checks (no disguised duplicate boards, reproducibility, KL recomputed outside the trainer, alternative validation sets) are in [`checks.csv`](results/runs/check/checks.csv). Every experiment with its prediction is in [`experiments.csv`](results/experiments.csv).

Options: `canon` relabels suits so suit-swapped boards look identical, `board_tex` adds board texture, `line_feats` adds the betting line as numbers, `augment` adds suit-shuffled copies, `rel` adds card ranks relative to the board ("second-highest card", "pairs the middle card") to the `all` features.

## My role

I built the distillation pipeline and ran the experiments: model sizes, features, suit canonicalization, and the leakage checks. I scored the final ensemble once on a sealed test, and measured the solver's own noise floor to see how close the model could get. I also taught the work hands-on as a series of one-on-one labs.

