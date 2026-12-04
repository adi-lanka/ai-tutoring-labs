"""One small training file from many boards: N random in-range rows per board. Run once; train on the output.

  python3 presample.py rows 10000 sample_10k.csv.gz     # 300 boards -> 3M rows (the trainer's comfortable max)
  python3 presample.py rows 3000 sample_3k.csv.gz       # ~1M rows: runs that finish in a minute or two

Reading 300 full board files takes minutes; reading one sample file takes seconds.
"""
import glob, os, sys
import pandas as pd

if len(sys.argv) < 4: sys.exit(__doc__)
src, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
files = sorted(glob.glob(os.path.join(src, "*.csv.gz")))
parts = []
for k, f in enumerate(files):
    d = pd.read_csv(f)
    if "in_range" in d: d = d[d["in_range"] > 0]
    if len(d) > n: d = d.sample(n, random_state=k)
    parts.append(d); print(f"\r{k + 1}/{len(files)} boards", end="", flush=True)
df = pd.concat(parts, ignore_index=True)
df.to_csv(out, index=False)
print(f"\n{len(files)} boards, {len(df):,} rows, {df['board'].str.split().str[:3].str.join(' ').nunique()} flops -> {out}")
