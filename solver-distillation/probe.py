"""Linear probes on a saved model's hidden layers: does the network represent poker concepts it was never told?

Usage:
  python train.py ... --save_model runs/x/model.npz      # weights + sampled train/val rows (no test rows)
  python probe.py runs/x/model.npz

For each concept and hidden layer, a logistic-regression probe is fit on training-board rows and scored
(AUC) on the validation boards, which the model never trained on. Four probes per concept and layer:
  trained    the trained model's hidden layer
  raw        the model's inputs (one probe per concept, the same for every layer)
  untrained  the same network at its initial weights (same seed, so exactly where training started)
  shuffled   the trained layer with the training labels shuffled (should sit near 0.5)
Then, for one concept (default bottom pair), the probe direction is added to that hidden layer in steps
(then ReLU, so activations stay non-negative) and the model's predicted action frequencies are printed.

Concepts (the turn board = flop + dealt card; made flushes and straights are never counted as draws or pairs):
  bottom pair   one hole card pairs the lowest board rank; no pocket pair, the other card pairs nothing
  middle pair   the same with a board rank strictly between the highest and the lowest
  bottom two pair / top two pair   each hole card pairs a different unpaired board card: the two lowest / two highest board ranks
  flush draw    exactly four of one suit between hand and board, at least one of them in the hand
  oesd          four ranks in a row between hand and board, open at both ends (2345 counts, JQKA does not), using a hole card
  ace of fd suit  holds the ace of a suit with 2-3 cards on the board; scored only on boards that have such a suit
"""
import argparse, sys
import numpy as np, pandas as pd
from train import MLP, SLOTS, card, scores

CONCEPTS = ["bottom pair", "middle pair", "bottom two pair", "top two pair", "flush draw", "oesd", "ace of fd suit"]


# ---------- concept labels ----------
def has_straight(rs):
    rs = set(rs) | ({-1} if 12 in rs else set())
    return any(all(x in rs for x in range(lo, lo + 5)) for lo in range(-1, 9))


def concepts(board, hand):
    """board: 'Qc Jd 7d 2s', hand: 'AhKd'. Returns {concept: 0/1, or None when the concept doesn't apply}."""
    b = [card(c) for c in board.split()]; h = [card(hand[:2]), card(hand[2:])]
    br = [r for r, _ in b]; bs = [s for _, s in b]; hr = [r for r, _ in h]; hs = [s for _, s in h]
    allr, alls = br + hr, bs + hs
    made_flush = max(alls.count(s) for s in range(4)) >= 5; made_straight = has_straight(allr)
    made = made_flush or made_straight
    ranks = sorted(set(br)); pocket = hr[0] == hr[1]
    hits = [r for r in hr if r in br]
    one_pair = not pocket and len(hits) == 1 and not made
    two_pair = not pocket and len(hits) == 2 and all(br.count(r) == 1 for r in hr) and not made   # each hole card pairs a different, unpaired board card
    out = {"bottom pair": int(one_pair and hits[0] == ranks[0]),
           "middle pair": int(one_pair and ranks[0] < hits[0] < ranks[-1]),
           "bottom two pair": int(two_pair and sorted(hr) == ranks[:2]),
           "top two pair": int(two_pair and sorted(hr) == ranks[-2:]),
           "flush draw": int(not made_flush and any(alls.count(s) == 4 and s in hs for s in range(4)))}
    oe = False
    if not made_straight:
        rs, brs = set(allr), set(br)
        oe = any(all(x in rs for x in range(lo, lo + 4)) and not all(x in brs for x in range(lo, lo + 4)) for lo in range(0, 9))
    out["oesd"] = int(oe)
    fd_suits = [s for s in range(4) if 2 <= bs.count(s) <= 3]
    out["ace of fd suit"] = int(any((12, s) in h for s in fd_suits)) if fd_suits else None
    return out


# ---------- probes ----------
def standardize(A, ref):
    mu = ref.mean(0); sd = ref.std(0); sd[sd < 1e-6] = 1
    return (A - mu) / sd, mu, sd


def fit_logreg(X, y, lam=10.0, iters=25):
    """L2 logistic regression by Newton steps (bias unpenalised). X standardised. Returns (w, bias)."""
    n, d = X.shape; Xb = np.concatenate([X, np.ones((n, 1), X.dtype)], 1).astype(np.float64)
    w = np.zeros(d + 1); reg = np.full(d + 1, lam); reg[-1] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
        g = Xb.T @ (p - y) + reg * w
        H = (Xb * (p * (1 - p))[:, None]).T @ Xb + np.diag(reg + 1e-6)
        step = np.linalg.solve(H, g); w -= step
        if np.abs(step).max() < 1e-6: break
    return w[:-1], w[-1]


def auc(score, y):
    r = pd.Series(score).rank().values; pos = y == 1; n1, n0 = pos.sum(), (~pos).sum()
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else float("nan")


def probe(Atr, ytr, Ava, yva):
    Ztr, mu, sd = standardize(Atr, Atr); w, c = fit_logreg(Ztr, ytr)
    return auc(((Ava - mu) / sd) @ w + c, yva), w / sd       # AUC, direction in raw activation units


# ---------- model ----------
def hidden(W, B, X, bs=65536):
    """Post-ReLU activations of every hidden layer."""
    out = [[] for _ in W[:-1]]
    for i in range(0, len(X), bs):
        a = X[i:i + bs]
        for k in range(len(W) - 1):
            a = np.maximum(a @ W[k] + B[k], 0); out[k].append(a)
    return [np.concatenate(o) for o in out]


def predict_from(W, B, A, layer, mask):
    """Run the rest of the network from hidden layer `layer` (0-based) activations A."""
    a = A
    for k in range(layer + 1, len(W)):
        a = a @ W[k] + B[k]
        if k < len(W) - 1: a = np.maximum(a, 0)
    return MLP.masked_softmax(a, mask)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help=".npz from train.py --save_model")
    ap.add_argument("--steer", default="bottom pair", choices=CONCEPTS)
    ap.add_argument("--layer", type=int, default=0, help="hidden layer to steer, 1-based (default: the one whose probe scores best)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    m = np.load(a.model); nl = int(m["n_layers"])
    W = [m[f"W{i}"] for i in range(nl)]; B = [m[f"b{i}"] for i in range(nl)]
    print(f"model: {a.model}   layers {[w.shape[1] for w in W[:-1]]} -> {W[-1].shape[1]}   flags: {m['flags']}")
    Xtr, Xva, Mva = m["train_X"], m["val_X"], m["val_mask"]
    # check the saved weights reproduce the saved predictions
    full = hidden(W, B, Xva[:5000]); P = predict_from(W, B, full[-1], nl - 2, Mva[:5000])
    print(f"reload check: max |P - saved P| = {np.abs(P - m['val_P'][:5000]).max():.2e}")
    labels = {}
    for split in ("train", "val"):
        lab = [concepts(b, h) for b, h in zip(m[f"{split}_board"], m[f"{split}_hand"])]
        labels[split] = {c: np.array([np.nan if x[c] is None else x[c] for x in lab]) for c in CONCEPTS}
    print(f"probe rows: {len(Xtr):,} from training boards, {len(Xva):,} from {len(set(m['val_root']))} validation boards")

    init = MLP(W[0].shape[0], [w.shape[1] for w in W[:-1]], W[-1].shape[1], int(m["seed"]))   # the exact starting weights
    H = {"trained": (hidden(W, B, Xtr), hidden(W, B, Xva)), "untrained": (hidden(init.W, init.b, Xtr), hidden(init.W, init.b, Xva))}
    rng = np.random.default_rng(a.seed); res, dirs = [], {}
    for c in CONCEPTS:
        ytr, yva = labels["train"][c], labels["val"][c]; ok_tr, ok_va = ~np.isnan(ytr), ~np.isnan(yva)
        ytr, yva = ytr[ok_tr], yva[ok_va]
        raw, _ = probe(Xtr[ok_tr], ytr, Xva[ok_va], yva)
        for k in range(nl - 1):
            t, dirs[(c, k)] = probe(H["trained"][0][k][ok_tr], ytr, H["trained"][1][k][ok_va], yva)
            u, _ = probe(H["untrained"][0][k][ok_tr], ytr, H["untrained"][1][k][ok_va], yva)
            s, _ = probe(H["trained"][0][k][ok_tr], rng.permutation(ytr), H["trained"][1][k][ok_va], yva)
            res.append((c, yva.mean(), int(ok_va.sum()), k + 1, t, u, s, raw))
        print(f"  {c} done", file=sys.stderr)

    print(f"\nAUC on validation boards (probe fit on training boards; 0.5 = chance, 1 = perfect)")
    print(f"{'concept':<16}{'val rate':>9}{'layer':>7}{'trained':>9}{'untrained':>11}{'shuffled':>10}{'raw input':>11}")
    for c, rate, n, k, t, u, s, raw in res:
        first = k == 1
        print(f"{c if first else '':<16}{(f'{rate:.1%}' if first else ''):>9}{k:>7}{t:>9.3f}{u:>11.3f}{s:>10.3f}{(f'{raw:.3f}' if first else ''):>11}")

    # ---------- behaviour: does the model play each concept like the solver? ----------
    if "val_T" in m.files:
        T, Pv = m["val_T"], m["val_P"]; chk = Mva[:, SLOTS.index("check")]; fac = Mva[:, SLOTS.index("fold")]
        def f(P, sel, slot): return P[sel, SLOTS.index(slot)].mean() if sel.any() else float("nan")
        print(f"\nhow the model plays each concept on validation boards (solver / model; KL = the model's mean KL on those rows)")
        print(f"{'concept':<17}{'rows':>7}{'check':>15}{'fold':>15}{'call':>15}{'raise':>15}{'KL':>8}")
        for c in ["all val rows"] + CONCEPTS:
            sel = np.ones(len(T), bool) if c == "all val rows" else labels["val"][c] == 1
            cells = [(f(T, sel & chk, "check"), f(Pv, sel & chk, "check"))] + \
                    [(f(T, sel & fac, s), f(Pv, sel & fac, s)) for s in ("fold", "call")] + \
                    [(f(T, sel & fac, "raise_s") + f(T, sel & fac, "raise_b"), f(Pv, sel & fac, "raise_s") + f(Pv, sel & fac, "raise_b"))]
            print(f"{c:<17}{sel.sum():>7,}" + "".join(f"{f'{s:.0%} / {p:.0%}':>15}" for s, p in cells) + f"{scores(T[sel], Pv[sel], Mva[sel])['kl']:>8.3f}")

    # ---------- steering ----------
    c = a.steer; rows = [r for r in res if r[0] == c]
    k = (a.layer - 1) if a.layer else max(rows, key=lambda r: r[4])[3] - 1
    yva = labels["val"][c]; A = H["trained"][1][k]
    d = dirs[(c, k)]; d = d / np.linalg.norm(d)
    proj = A @ d; gap = proj[yva == 1].mean() - proj[yva == 0].mean()       # how far apart real positives and negatives sit
    print(f"\nsteering '{c}' at hidden layer {k + 1}: probe direction (unit length) scaled by the natural gap "
          f"{gap:.2f} = mean projection of {c} rows minus the rest; added after the ReLU, then ReLU again")
    neg = yva == 0; check_node = Mva[:, SLOTS.index("check")]; face = Mva[:, SLOTS.index("fold")]
    groups = [("not facing a bet", neg & check_node, [("check", ["check"]), ("bet", ["bet_s", "bet_b"])]),
              ("facing a bet", neg & face, [("fold", ["fold"]), ("call", ["call"]), ("raise", ["raise_s", "raise_b"])])]
    rand = rng.normal(size=d.shape); rand /= np.linalg.norm(rand)
    steps = [-2, -1, 0, 0.5, 1, 2, 4]
    for gname, sel, cols in groups:
        def freqs(P):
            return [P[:, [SLOTS.index(s) for s in ss]].sum(1).mean() for _, ss in cols]
        print(f"\n  {gname}: {sel.sum():,} val rows that are not {c}")
        print(f"  {'step (x gap)':<22}" + "".join(f"{n:>8}" for n, _ in cols))
        for st in steps:
            P = predict_from(W, B, np.maximum(A[sel] + st * gap * d, 0), k, Mva[sel])
            print(f"  {st:<22g}" + "".join(f"{f:>8.1%}" for f in freqs(P)))
        P = predict_from(W, B, np.maximum(A[sel] + 4 * gap * rand, 0), k, Mva[sel])
        print(f"  {'random dir, 4':<22}" + "".join(f"{f:>8.1%}" for f in freqs(P)))
        pos = (yva == 1) & (check_node if gname.startswith("not") else face)
        P = predict_from(W, B, A[pos], k, Mva[pos])
        print(f"  {'real ' + c + ' rows':<22}" + "".join(f"{f:>8.1%}" for f in freqs(P)) + f"   ({pos.sum():,} rows, unsteered)")


if __name__ == "__main__":
    main()
