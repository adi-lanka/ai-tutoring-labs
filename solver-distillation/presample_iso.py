"""presample.py plus averaged targets for suit-isomorphic twins (train.py --iso_targets reads them).

  python3 presample_iso.py rows 10000 sample_10k_iso.csv.gz

Samples exactly the rows presample.py samples (same files, same order, same random_state), and adds iso_slot_*:
the mean strategy over every in-range row of the FULL board file that is the same spot up to a suit relabelling
(same line and player, same hand and turn card once suits are put in canonical order: see canon_key in train.py).
The solver should give twins identical strategies; the spread between them is solver noise. Prints that spread.
"""
import glob, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from train import canon_key, SLOTS

def one(args):
    k, f, n = args
    d = pd.read_csv(f)
    if "in_range" in d: d = d[d["in_range"] > 0]
    root = [" ".join(c for c in b.split() if c != str(dl)) for b, dl in zip(d["board"], d["dealt"])]
    key = pd.Series([canon_key(r, dl, h) for r, dl, h in zip(root, d["dealt"], d["hand"])], index=d.index) + "|" + d["line"].astype(str) + "@" + d["player"].astype(str)
    cols = ["slot_" + s for s in SLOTS]
    mean = d[cols].groupby(key).transform("mean")
    T, M = np.nan_to_num(d[cols].to_numpy(float)), np.clip(np.nan_to_num(mean.to_numpy(float)), 1e-9, 1)
    kl = np.where(T > 0, T * np.log(np.clip(T, 1e-12, 1) / M), 0).sum(1)
    twins = key.map(key.value_counts()).to_numpy() > 1
    if len(d) > n: d = d.sample(n, random_state=k)
    for c in cols: d["iso_" + c] = mean.loc[d.index, c]
    return k, d, float(kl[twins].mean()) if twins.any() else 0.0, float(twins.mean())

if __name__ == "__main__":
    if len(sys.argv) < 4: sys.exit(__doc__)
    src, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    files = sorted(glob.glob(os.path.join(src, "*.csv.gz")))
    parts, kls, tw = [None] * len(files), [], []
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as p:
        for i, (k, d, kl, t) in enumerate(p.imap_unordered(one, [(k, f, n) for k, f in enumerate(files)])):
            parts[k] = d; kls.append(kl); tw.append(t); print(f"\r{i + 1}/{len(files)} boards", end="", flush=True)
    df = pd.concat(parts, ignore_index=True); df.to_csv(out, index=False)
    print(f"\n{len(files)} boards, {len(df):,} rows -> {out}")
    print(f"rows with a twin: {np.mean(tw):.1%}   mean KL(row || twin average) on those rows: {np.mean(kls):.4f} (solver noise between twins)")
