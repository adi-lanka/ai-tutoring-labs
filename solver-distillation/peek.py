"""Show solver vs model for ONE hand across every river, from train.py --save_preds output.

Usage:  python peek.py preds.csv AhKh                 # first decision node (the root line)
        python peek.py preds.csv AhKh --line "CHECK" --player 0
        python peek.py preds.csv --list                # list the lines/players available
        python peek.py preds.csv AhKh --board Td9d8c    # several boards in the file: pick one (default: the first)
Hidden rivers are marked *. Probabilities as percentages; '.' = action not legal at this node.
"""
import argparse, pandas as pd
SLOTS = ["check", "call", "fold", "bet_s", "bet_b", "raise_s", "raise_b"]
ap = argparse.ArgumentParser(); ap.add_argument("preds"); ap.add_argument("hand", nargs="?")
ap.add_argument("--board", default=None); ap.add_argument("--line", default=None); ap.add_argument("--player", type=int, default=None); ap.add_argument("--list", action="store_true")
a = ap.parse_args()
df = pd.read_csv(a.preds, keep_default_na=False, na_values=[""])
if "root" in df and df["root"].nunique() > 1:
    want = a.board.replace(",", "").replace(" ", "") if a.board else None
    roots = sorted(df["root"].unique()); pick = next((r for r in roots if r.replace(" ", "") == want), None) if want else roots[0]
    if pick is None: raise SystemExit(f"board {a.board} not in file; have: {', '.join(r.replace(' ', '') for r in roots)}")
    print(f"board {pick}  (others in file: {', '.join(r.replace(' ', '') for r in roots if r != pick)})"); df = df[df["root"] == pick]
if a.list or not a.hand:
    print(df.groupby(["line", "player"]).size().rename("rows").reset_index().to_string(index=False)); raise SystemExit
sel = df[df["hand"] == a.hand]
if sel.empty:
    flip = a.hand[2:] + a.hand[:2]; sel = df[df["hand"] == flip]
    if sel.empty:
        near = sorted(h for h in df["hand"].unique() if a.hand[0] in h and a.hand[2] in h)[:12]
        raise SystemExit(f"hand {a.hand} isn't in this data (not in the range, or blocked by the board). Similar: {' '.join(near)}")
    a.hand = flip
line = a.line if a.line is not None else sel["line"].iloc[0]; player = a.player if a.player is not None else sel["player"].iloc[0]
sel = sel[(sel["line"] == line) & (sel["player"] == player)].sort_values(["bucket", "dealt"])
legal = [s for s in SLOTS if sel["solver_" + s].notna().any()]
print(f"hand {a.hand}   line '{line}'   player {player}   actions: {sel['actions'].iloc[0]}\n")
print(f"{'river':<7}{'bucket':<10}" + "".join(f"{'S:'+s:>9}{'M:'+s:>9}" for s in legal))
for _, r in sel.iterrows():
    cells = "".join(f"{(r['solver_'+s]*100):>8.0f}%{(r['model_'+s]*100):>8.0f}%" if pd.notna(r['solver_'+s]) else f"{'.':>9}{'.':>9}" for s in legal)
    print(f"{r['dealt'] + ('*' if r['hidden'] else ''):<7}{r['bucket']:<10}{cells}")
