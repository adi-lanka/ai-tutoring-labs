"""One experiment on the fixed split, with test numbers kept sealed.

  python3 run_exp.py "bigger model" 0.24 --size medium        # name, predicted val KL ("" if none), then train.py overrides
  python3 run_exp.py "baseline" "" --log runs/scratch.csv      # extra flags are passed through; later flags win

Runs train.py on sample_10k.csv.gz --holdout boards:30 --val 20 --seed 0 (baseline: --features all --size small
--limit 1000000), saves the full log and predictions under runs/<id>/, and prints only train and val numbers.
Appends one row to experiments.csv (val only, with the prediction) and writes val/train curves for the dashboard:
  runs/<id>/curves_by_board.csv   per validation board: mean solver vs model bet-or-raise share, KL, top1
  runs/<id>/curves_calib.csv      per action, split (val/train), model-probability bin: mean model vs mean solver
Test rows (hidden boards) never reach anything this script prints or writes outside train.log and results.csv.
"""
import csv, os, re, subprocess, sys, time
import numpy as np, pandas as pd

BASE = ["sample_10k.csv.gz", "--holdout", "boards:30", "--val", "20", "--seed", "0",
        "--features", "all", "--size", "small", "--limit", "1000000"]
SLOTS = ["check", "call", "fold", "bet_s", "bet_b", "raise_s", "raise_b"]; AGG = ["bet_s", "bet_b", "raise_s", "raise_b"]
LOG = "experiments.csv"
COLS = ["id", "time", "experiment", "flags", "predicted_val_kl", "model", "params", "train_rows",
        "node_val_kl", "bucket_val_kl", "model_val_kl", "model_val_top1", "model_train_kl"]

if len(sys.argv) < 3: sys.exit(__doc__)
name, pred, extra = sys.argv[1], sys.argv[2], sys.argv[3:]
if "--sample" in extra:   # a different sample file with the same rows (e.g. sample_10k_iso.csv.gz)
    i = extra.index("--sample"); BASE[0] = extra[i + 1]; del extra[i:i + 2]
rid = time.strftime("%Y%m%d-%H%M%S"); out = os.path.join("runs", rid); os.makedirs(out, exist_ok=True)
cmd = [sys.executable, "train.py", *BASE, *extra, "--save_preds", os.path.join(out, "preds.csv.gz")]
t0 = time.time()
with open(os.path.join(out, "train.log"), "w") as f:
    rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
text = open(os.path.join(out, "train.log")).read()
if rc != 0:
    err = [l for l in text.splitlines() if "test" not in l.lower()][-15:]
    sys.exit(f"train.py failed (exit {rc}); last lines without test numbers:\n" + "\n".join(err))

# train/val table rows only: "<model>  <split>  <slice>  <rows>  <kl>  <top1>  <pure>"
scores = {}
for l in text.splitlines():
    p = l.split()
    if len(p) == 7 and p[1] in ("train", "val") and p[2] == "all":
        scores[(p[0], p[1])] = dict(rows=int(p[3].replace(",", "")), kl=float(p[4]), top1=float(p[5]))
model = next((k[0] for k in scores if k[0] not in ("node_avg", "hand_bucket_avg")), "")
params = (re.search(r"= ([\d,]+) parameters", text) or [None, ""])[1].replace(",", "")
val_boards = re.search(r"validation boards \(\d+\): (.*)", text)[1].split(", ")

prev = pd.read_csv(LOG) if os.path.exists(LOG) else pd.DataFrame(columns=COLS)
row = dict(id=rid, time=time.strftime("%Y-%m-%d %H:%M"), experiment=name, flags=" ".join(extra + ([f"[{BASE[0]}]"] if BASE[0] != "sample_10k.csv.gz" else [])) or "(baseline)",
           predicted_val_kl=pred, model=model, params=params, train_rows=scores[(model, "train")]["rows"],
           node_val_kl=scores[("node_avg", "val")]["kl"], bucket_val_kl=scores[("hand_bucket_avg", "val")]["kl"],
           model_val_kl=scores[(model, "val")]["kl"], model_val_top1=scores[(model, "val")]["top1"],
           model_train_kl=scores[(model, "train")]["kl"])
new = not os.path.exists(LOG)
with open(LOG, "a", newline="") as f:
    w = csv.DictWriter(f, COLS)
    if new: w.writeheader()
    w.writerow(row)

# curves from predictions: drop hidden (test) rows before anything else
df = pd.read_csv(os.path.join(out, "preds.csv.gz"), keep_default_na=False, na_values=[""])
df = df[df["hidden"].astype(str) != "True"].copy()
df["board"] = df["root"].str.replace(" ", ""); df["split"] = np.where(df["board"].isin(val_boards), "val", "train")
S = df[["solver_" + s for s in SLOTS]].to_numpy(float); M = df[["model_" + s for s in SLOTS]].to_numpy(float)
legal = ~np.isnan(S); S0 = np.nan_to_num(S); M0 = np.clip(np.nan_to_num(M), 1e-9, 1)
df["kl"] = np.where(legal & (S0 > 0), S0 * np.log(np.clip(S0, 1e-12, 1) / M0), 0).sum(1)
df["top1"] = (np.where(legal, S0, -1).argmax(1) == np.where(legal, M0, -1).argmax(1)).astype(float)
ai = [SLOTS.index(s) for s in AGG]
df["solver_aggr"] = S0[:, ai].sum(1); df["model_aggr"] = np.nan_to_num(M)[:, ai].sum(1)
v = df[df["split"] == "val"]
v.groupby("board").agg(solver_aggr=("solver_aggr", "mean"), model_aggr=("model_aggr", "mean"), kl=("kl", "mean"),
    top1=("top1", "mean"), rows=("kl", "size")).reset_index().round(4).to_csv(os.path.join(out, "curves_by_board.csv"), index=False)
cal = []
for k, s in enumerate(SLOTS):
    for split in ("val", "train"):
        mm = legal[:, k] & (df["split"].to_numpy() == split)
        if not mm.any(): continue
        b = np.minimum((M0[mm, k] * 10).astype(int), 9)
        for i in range(10):
            sel = b == i
            if sel.sum() < 20: continue
            cal.append(dict(action=s, split=split, bin=round((i + .5) / 10, 2), model_mean=round(M0[mm, k][sel].mean(), 4),
                            solver_mean=round(S0[mm, k][sel].mean(), 4), rows=int(sel.sum())))
pd.DataFrame(cal).to_csv(os.path.join(out, "curves_calib.csv"), index=False)
os.remove(os.path.join(out, "preds.csv.gz"))   # ~100 MB per run, and it holds test rows

# report: val only
for l in text.splitlines():
    if l.strip().startswith("epoch"): print(l)
best = prev["model_val_kl"].min() if len(prev) else None
print(f"\n{name}  [{row['flags']}]  {model}, {params} params, {row['train_rows']:,} train rows, {time.time() - t0:.0f}s")
print(f"  val KL   model {row['model_val_kl']:.4f}  top1 {row['model_val_top1']:.3f}   node_avg {row['node_val_kl']:.4f}   "
      f"train KL {row['model_train_kl']:.4f}   predicted {pred or '-'}")
if best is not None:
    b = prev.loc[prev["model_val_kl"].idxmin()]
    print(f"  best before: {b['model_val_kl']:.4f} ({b['experiment']}, {b['id']})")
print(f"  -> {LOG}, {out}/curves_*.csv")
