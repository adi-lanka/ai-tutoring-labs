"""13x13 hand grids from train.py --save_preds output: Solver, Model and KL side by side.

Usage:  python3 grid.py preds.csv.gz              # writes grid.html next to it
        python3 grid.py preds.csv.gz --out mine.html --board Td9d8c

Combos are grouped into the 169 hand classes (pairs on the diagonal, suited above, offsuit below) for every
turn card + action line + player. Each cell is coloured by the class's mean action mix; the KL grid is the
mean KL(solver || model) over the class's combos. Hidden turn cards (the model never trained on them) carry a *.
Only hands in the acting player's range are in the file, so blank cells are hands he never holds there.
"""
import argparse, base64, json
import numpy as np, pandas as pd

SLOTS = ["check", "call", "fold", "bet_s", "bet_b", "raise_s", "raise_b"]
SHOW = ["raise_b", "raise_s", "bet_b", "bet_s", "check", "call", "fold"]   # left to right in a cell: aggressive first
R = "AKQJT98765432"; SUIT = {"c": "♣", "d": "♦", "h": "♥", "s": "♠"}

ap = argparse.ArgumentParser(); ap.add_argument("preds"); ap.add_argument("--out", default="grid.html"); ap.add_argument("--board", default=None)
a = ap.parse_args()
df = pd.read_csv(a.preds, keep_default_na=False, na_values=[""])
roots = sorted(df["root"].unique())
root = next((r for r in roots if r.replace(" ", "") == a.board.replace(",", "").replace(" ", "")), None) if a.board else roots[0]
if root is None: raise SystemExit(f"board {a.board} not in file; have: {', '.join(r.replace(' ', '') for r in roots)}")
df = df[df["root"] == root].copy()

S = df[["solver_" + s for s in SLOTS]].to_numpy(float); M = df[["model_" + s for s in SLOTS]].to_numpy(float)
legal = ~np.isnan(S); S0 = np.nan_to_num(S); M0 = np.clip(np.nan_to_num(M), 1e-9, 1)
df["kl"] = np.where(legal & (S0 > 0), S0 * np.log(np.clip(S0, 1e-12, 1) / M0), 0).sum(1)
for k, s in enumerate(SLOTS): df["s_" + s] = S0[:, k]; df["m_" + s] = np.nan_to_num(M[:, k])

def cls(h):   # "AhKs" -> row * 13 + col
    i, j = sorted((R.index(h[0]), R.index(h[2])))
    if i == j: return i * 13 + i
    return i * 13 + j if h[1] == h[3] else j * 13 + i
df["cls"] = df["hand"].map(cls)

def names(actions):   # slot -> display name, the way parse_dump.py assigns slots
    acts = actions.split("|"); out = {}
    bets = sorted((x for x in acts if x.startswith("BET")), key=lambda x: float(x.split()[1]))
    raises = sorted((x for x in acts if x.startswith("RAISE")), key=lambda x: float(x.split()[1]))
    for x in acts:
        if x in ("CHECK", "CALL", "FOLD"): out[x.lower()] = x.title()
        elif x in bets: out["bet_s" if x == bets[0] and len(bets) > 1 else "bet_b"] = f"Bet {float(x.split()[1]):g}"
        elif x in raises: out["raise_s" if x == raises[0] and len(raises) > 1 else "raise_b"] = f"Raise {float(x.split()[1]):g}"
        else: out["bet_b"] = x.title()
    return out

def line_label(line, player):
    steps = [s.title() if " " not in s else f"{s.split()[0].title()} {float(s.split()[1]):g}" for s in line.split("|") if s]
    return " · ".join(steps) + f"  →  player {player}"

lines = df[["line", "player", "actions"]].drop_duplicates().sort_values(["line", "player"]).reset_index(drop=True)
line_meta = []
for _, r in lines.iterrows():
    nm = names(r["actions"]); slots = [s for s in SHOW if s in nm]
    line_meta.append(dict(label=line_label(r["line"], r["player"]), slots=slots, names=[nm[s] for s in slots]))

RANK = "23456789TJQKA"
cards = df[["dealt", "bucket", "hidden"]].drop_duplicates("dealt")
cards = cards.assign(r=cards["dealt"].str[0].map(RANK.index)).sort_values(["r", "dealt"], ascending=[False, True])
card_meta = [dict(card=r["dealt"], label=r["dealt"][0] + SUIT[r["dealt"][1]], bucket=r["bucket"], hidden=str(r["hidden"]) == "True") for _, r in cards.iterrows()]

g = df.groupby(["dealt", "line", "player", "cls"]).agg(n=("kl", "size"), kl=("kl", "mean"),
    **{f"s_{s}": (f"s_{s}", "mean") for s in SLOTS}, **{f"m_{s}": (f"m_{s}", "mean") for s in SLOTS})
cap = float(np.quantile(g["kl"], 0.95))

# one byte string per (card, line): per class n, kl (2 bytes, x10000), solver mix, model mix (bytes, x250)
data = []
for c in card_meta:
    row = []
    for (_, r), meta in zip(lines.iterrows(), line_meta):
        k = len(meta["slots"]); buf = np.zeros((169, 3 + 2 * k), np.uint8)
        try: sub = g.loc[(c["card"], r["line"], r["player"])]
        except KeyError: sub = None
        if sub is not None:
            idx = sub.index.to_numpy()
            kl = np.minimum(np.round(sub["kl"].to_numpy() * 10000), 65535).astype(int)
            buf[idx, 0] = np.minimum(sub["n"].to_numpy(), 255); buf[idx, 1] = kl >> 8; buf[idx, 2] = kl & 255
            for j, s in enumerate(meta["slots"]):
                buf[idx, 3 + j] = np.round(sub["s_" + s].to_numpy() * 250).astype(int)
                buf[idx, 3 + k + j] = np.round(sub["m_" + s].to_numpy() * 250).astype(int)
        row.append(base64.b64encode(buf.tobytes()).decode())
    data.append(row)

board = " ".join(c[0] + SUIT[c[1]] for c in root.split())
payload = json.dumps(dict(board=board, cards=card_meta, lines=line_meta, data=data, cap=round(cap, 3)), separators=(",", ":"))
html = open(__file__.replace("grid.py", "grid_template.html")).read().replace("__PAYLOAD__", payload).replace("__BOARD__", board)
open(a.out, "w").write(html)
print(f"{root.replace(' ', '')}: {len(card_meta)} turn cards ({sum(c['hidden'] for c in card_meta)} hidden), {len(line_meta)} lines, "
      f"KL colour scale 0 to {cap:.3f} (95th percentile of cells) -> {a.out}")
