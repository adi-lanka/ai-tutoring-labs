"""How much do two solves of the SAME board disagree? That's the teacher's noise floor for KL.

  python compare_solves.py rows/Jh9h4c.csv.gz rows_tight/Jh9h4c.csv.gz

Solve the main board twice (e.g. accuracy 0.5 and 0.2, or the same settings twice), parse both, run this.
It joins the two files on (dealt card, line, player, hand) and prints mean KL(A || B), top-1 agreement and
pure-vs-mixed agreement, overall and per street/bucket-free. If the model's test KL is near this number, the model is
as close to the solver as the solver is to itself; chasing lower is chasing noise. Rows only in one file are reported.
"""
import sys, numpy as np, pandas as pd
SLOTS = ["check", "call", "fold", "bet_s", "bet_b", "raise_s", "raise_b"]
if len(sys.argv) < 3: sys.exit(__doc__)
A, B = (pd.read_csv(f) for f in sys.argv[1:3])
for d in (A, B):
    if "in_range" in d: d.drop(d[d["in_range"] == 0].index, inplace=True)
    elif "uniform" in d: d.drop(d[d["uniform"] == 1].index, inplace=True)
key = ["dealt", "line", "player", "hand"]
m = A.merge(B, on=key, suffixes=("_a", "_b"))
print(f"A: {len(A):,} rows   B: {len(B):,} rows   matched: {len(m):,}   only in A: {len(A) - len(m):,}   only in B: {len(B) - len(m):,}")
if (m["actions_a"] != m["actions_b"]).any(): print(f"WARNING: {int((m['actions_a'] != m['actions_b']).sum()):,} matched nodes have different action sets (different trees?)")
Ta = m[["slot_" + s + "_a" for s in SLOTS]].values.astype(np.float32); Tb = m[["slot_" + s + "_b" for s in SLOTS]].values.astype(np.float32)
mask = ~np.isnan(Ta) & ~np.isnan(Tb); Ta = np.nan_to_num(Ta); Tb = np.nan_to_num(Tb); eps = 1e-9
kl = (np.where(mask, Ta, 0) * (np.log(Ta + eps) - np.log(np.where(mask, Tb, 1) + eps))).sum(1)
top1 = np.where(mask, Ta, -1).argmax(1) == np.where(mask, Tb, -1).argmax(1)
pure = (Ta.max(1) >= 0.9) == (Tb.max(1) >= 0.9)
print(f"\nteacher vs teacher:  KL(A||B) {kl.mean():.4f}   top1 agreement {top1.mean():.3f}   pure/mixed agreement {pure.mean():.3f}")
mixed = (Ta.max(1) < 0.9)
print(f"on A's pure decisions ({(~mixed).mean():.0%} of rows): KL {kl[~mixed].mean():.4f}     on A's mixed decisions: KL {kl[mixed].mean():.4f}")
q = np.quantile(kl, [0.5, 0.9, 0.99]); print(f"KL per decision: median {q[0]:.4f}   90th pct {q[1]:.4f}   99th pct {q[2]:.4f}")
print("\nCompare with a model's test KL in results.csv: below this number is noise, not skill.")
