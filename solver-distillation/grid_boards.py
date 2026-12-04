"""Strategy grids for many boards: one grid.py page per board plus an index ranking the boards by KL.

  python3 grid_boards.py runs/check/grids/val_full_preds.csv.gz runs/check/grids/site --floor 0.1213 --extra "Jh9h4c=0.1270"

Input: predictions for validation boards only (no test rows). Writes <out>/index.html and <out>/boards/<board>.html.
--floor draws the teacher-noise line; --extra adds a board that is not in the file (e.g. one held out in another run)
as a grey reference bar without a page.
"""
import argparse, json, os, subprocess, sys
import numpy as np, pandas as pd

SLOTS = ["check", "call", "fold", "bet_s", "bet_b", "raise_s", "raise_b"]
ap = argparse.ArgumentParser(); ap.add_argument("preds"); ap.add_argument("out")
ap.add_argument("--floor", type=float, default=None); ap.add_argument("--extra", default="")
a = ap.parse_args()
os.makedirs(os.path.join(a.out, "boards"), exist_ok=True)
df = pd.read_csv(a.preds, keep_default_na=False, na_values=[""])
S = df[["solver_" + s for s in SLOTS]].to_numpy(float); M = df[["model_" + s for s in SLOTS]].to_numpy(float)
L = ~np.isnan(S); S0 = np.nan_to_num(S)
df["kl"] = np.where(L & (S0 > 0), S0 * np.log(np.clip(S0, 1e-12, 1) / np.clip(np.nan_to_num(M), 1e-9, 1)), 0).sum(1)
df["pure"] = S0.max(1) >= 0.9
df["board"] = df["root"].str.replace(" ", "")
tmp = os.path.join(a.out, "tmp"); os.makedirs(tmp, exist_ok=True)
grid = os.path.join(os.path.dirname(os.path.abspath(__file__)), "grid.py")
boards, procs = [], []
for b, g in df.groupby("board"):   # grid.py reads its whole input, so give it one board's rows; run 8 at a time
    f = os.path.join(tmp, f"{b}.csv.gz"); g.drop(columns=["kl", "pure", "board"]).to_csv(f, index=False)
    procs.append((b, subprocess.Popen([sys.executable, grid, f, "--out", os.path.join(a.out, "boards", f"{b}.html")], stdout=subprocess.DEVNULL)))
    if len(procs) - sum(p.poll() is not None for _, p in procs) >= 8: procs[-8][1].wait()
    boards.append(dict(board=b, kl=round(float(g["kl"].mean()), 4), pure=round(float(g.loc[g["pure"], "kl"].mean()), 4),
                       mixed=round(float(g.loc[~g["pure"], "kl"].mean()), 4), rows=int(len(g))))
back = '<a href="../index.html" style="display:inline-block;margin:12px max(16px, env(safe-area-inset-left, 0px)) 0;font:14px system-ui,sans-serif;color:inherit">← All boards</a>'
for b, p in procs:
    if p.wait() != 0: sys.exit(f"grid.py failed on {b}")
    page = os.path.join(a.out, "boards", f"{b}.html"); h = open(page).read()
    open(page, "w").write(h.replace("<body>", "<body>" + back, 1)); os.remove(os.path.join(tmp, f"{b}.csv.gz"))
os.rmdir(tmp)
boards.sort(key=lambda r: -r["kl"])
extra = [dict(board=k, kl=float(v)) for k, v in (x.split("=") for x in a.extra.split(",") if x)]
mean = float(df["kl"].mean())
payload = json.dumps(dict(boards=boards, extra=extra, floor=a.floor, mean=round(mean, 4), rows=int(len(df))), separators=(",", ":"))
open(os.path.join(a.out, "index.html"), "w").write(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "grid_boards_template.html")).read().replace("__PAYLOAD__", payload))
print(f"{len(boards)} boards, {len(df):,} decisions, mean KL {mean:.4f} -> {a.out}/index.html")
