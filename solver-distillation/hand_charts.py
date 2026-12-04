"""Hand-chart data for the dashboard from train.py --save_preds output, validation boards only.

  python3 hand_charts.py runs/check/val_preds.csv.gz runs/check/charts/

Writes (all val rows; test rows must already be gone from the input):
  hand_kl.csv     board x hand class (169): rows, mean KL, solver and model bet-or-raise share, over every spot and turn card
                  (board "all" = every val board pooled)
  hand_spots.csv  board x spot x hand class for the most common spots: rows, KL, solver and model mix per action slot
  spots.csv       the spots: id, line label, player, action names per slot, val rows
A spot is an action line + the player to act, averaged over turn cards. Classes as grid.py: pairs on the diagonal,
suited above it, offsuit below (row/col order AKQJT98765432).
"""
import os, sys
import numpy as np, pandas as pd

SLOTS = ["check", "call", "fold", "bet_s", "bet_b", "raise_s", "raise_b"]; AGG = ["bet_s", "bet_b", "raise_s", "raise_b"]
R = "AKQJT98765432"; N_SPOTS = 8


def cls(h):
    i, j = sorted((R.index(h[0]), R.index(h[2])))
    return i * 13 + i if i == j else (i * 13 + j if h[1] == h[3] else j * 13 + i)


def names(actions):   # slot -> display name, as grid.py
    acts = actions.split("|"); out = {}
    bets = sorted((x for x in acts if x.startswith("BET")), key=lambda x: float(x.split()[1]))
    raises = sorted((x for x in acts if x.startswith("RAISE")), key=lambda x: float(x.split()[1]))
    for x in acts:
        if x in ("CHECK", "CALL", "FOLD"): out[x.lower()] = x.title()
        elif x in bets: out["bet_s" if x == bets[0] and len(bets) > 1 else "bet_b"] = f"Bet {float(x.split()[1]):g}"
        elif x in raises: out["raise_s" if x == raises[0] and len(raises) > 1 else "raise_b"] = f"Raise {float(x.split()[1]):g}"
    return out


def line_label(line):
    steps = [s.title() if " " not in s else f"{s.split()[0].title()} {float(s.split()[1]):g}" for s in str(line).split("|") if s and s != "nan"]
    return " · ".join(steps) or "first to act"


src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
df = pd.read_csv(src, keep_default_na=False, na_values=[""])
if df["hidden"].astype(str).eq("True").any(): sys.exit("input holds test rows: filter to val boards first")
S = df[["solver_" + s for s in SLOTS]].to_numpy(float); M = df[["model_" + s for s in SLOTS]].to_numpy(float)
legal = ~np.isnan(S); S0 = np.nan_to_num(S); M0 = np.clip(np.nan_to_num(M), 1e-9, 1)
df["kl"] = np.where(legal & (S0 > 0), S0 * np.log(np.clip(S0, 1e-12, 1) / M0), 0).sum(1)
ai = [SLOTS.index(s) for s in AGG]
df["s_aggr"] = S0[:, ai].sum(1); df["m_aggr"] = np.nan_to_num(M)[:, ai].sum(1)
for k, s in enumerate(SLOTS): df["s_" + s] = S0[:, k]; df["m_" + s] = np.nan_to_num(M[:, k])
df["board"] = df["root"].str.replace(" ", ""); df["cls"] = df["hand"].map(cls)
df["spot"] = df["line"].astype(str) + "@" + df["player"].astype(str)

agg = dict(rows=("kl", "size"), kl=("kl", "mean"), solver_aggr=("s_aggr", "mean"), model_aggr=("m_aggr", "mean"))
hk = pd.concat([df.groupby(["board", "cls"]).agg(**agg).reset_index(), df.assign(board="all").groupby(["board", "cls"]).agg(**agg).reset_index()])
hk.round(4).to_csv(os.path.join(out, "hand_kl.csv"), index=False)

top = df["spot"].value_counts().head(N_SPOTS).index.tolist()
sp = []
for i, s in enumerate(top):
    r = df[df["spot"] == s].iloc[0]; nm = names(r["actions"])
    sp.append(dict(spot=i + 1, line=line_label(r["line"]), player=int(r["player"]), rows=int((df["spot"] == s).sum()),
                   **{f"name_{k}": nm.get(k, "") for k in SLOTS}))
pd.DataFrame(sp).to_csv(os.path.join(out, "spots.csv"), index=False)
d = df[df["spot"].isin(top)].copy(); d["spot"] = d["spot"].map({s: i + 1 for i, s in enumerate(top)})
mix = {f"s_{s}": (f"s_{s}", "mean") for s in SLOTS} | {f"m_{s}": (f"m_{s}", "mean") for s in SLOTS}
hs = pd.concat([d.groupby(["board", "spot", "cls"]).agg(rows=("kl", "size"), kl=("kl", "mean"), **mix).reset_index(),
                d.assign(board="all").groupby(["board", "spot", "cls"]).agg(rows=("kl", "size"), kl=("kl", "mean"), **mix).reset_index()])
hs.round(3).to_csv(os.path.join(out, "hand_spots.csv"), index=False)
print(f"{df['board'].nunique()} val boards, {len(df):,} rows; hand_kl {len(hk):,} rows, hand_spots {len(hs):,} rows over {len(top)} spots; "
      f"overall KL {df['kl'].mean():.4f}")
