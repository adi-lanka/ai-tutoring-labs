"""Distil a solver: predict TexasSolver's action frequencies from cards + line, test on hidden cards.

Usage examples (rows files come from parse_dump.py or solve_boards.py, one per board):
  python train.py rows/Jh9h4c2s.csv.gz --holdout within:2 --features all --size medium
  python train.py rows/Jh9h4c2s.csv.gz --holdout bucket:flush --features raw
  python train.py rows/*.csv.gz --holdout board:Td9d8c2s --features all --limit 3000000    # several boards, hide one

What varies (the levers):
  --holdout   within:N     hide N dealt cards from every bucket (interpolation)
              cards:Kh,8c  hide exactly these cards
              bucket:NAME  hide every dealt card in one bucket: flush, straight, paired, overcard, blank (extrapolation)
              random:N     hide N dealt cards at random
              board:Td9d8c2s        hide every river of that board (several boards only; join two with +)
              boards:20             hide 20 boards at random; prints the spread over boards and how many the model wins
  --val N     also set aside N boards (or N cards, one board) for validation: pick knobs on val, read test ONCE at the end
  --features  raw    the cards only (hand ranks/suits, dealt card rank/suit, line, player)
              flags  raw + what the dealt card does to the board (completes flush, pairs board, ...)
              all    flags + what the hand makes with the board (flush, pair, top pair, straight, ...)
  --canon     suits don't matter: relabel suits per board so suit-swapped boards look identical
  --all_hands keep hands the acting player never holds (the dump has a strategy for every hand at every node;
              about 2 of 3 rows are such hands; dropped by default when the rows carry in_range)
  --size      tiny / small / medium / large  (MLP widths)
  --epochs    passes over the training rows (default 6)

Scores (lower KL is better):
  kl        mean KL(solver || model) per decision
  top1      how often the model's most likely action is the solver's
  pure      how often it gets "pure vs mixed" right (pure = one action >= 0.9)
Two baselines are always printed: node_avg (ignores the hand) and hand_bucket_avg (same hand, same line,
averaged over the training cards in the same bucket; falls back to node_avg when it has nothing).
With several boards, node_avg is the same node on the same board (for a hidden board: the same node
averaged over the other boards), and the model is also told which cards are on the board.
Memory: ~0.8 GB per million rows. Past ~3M rows use --limit, and with many boards --per_board (e.g. 30000).
Every run appends one line per model to results.csv.
"""
import argparse, itertools, math, os, sys, time
import numpy as np, pandas as pd

RANKS = "23456789TJQKA"; SUITS = "cdhs"
SLOTS = ["check", "call", "fold", "bet_s", "bet_b", "raise_s", "raise_b"]
SIZES = {"tiny": [32], "small": [128], "medium": [256, 256], "large": [512, 512, 512]}


def card(c):
    return RANKS.index(c[0]), SUITS.index(c[1])


# ---------- what a dealt card does to the board ----------
def straight_windows(ranks, need=3):
    """Rank windows (5 in a row, wheel included) with at least `need` of their ranks on the board."""
    rs = set(ranks)
    wins = set()
    for lo in range(-1, 9):                      # -1 = wheel A2345
        win = {12 if lo + i < 0 else lo + i for i in range(5)}
        if len(win & rs) >= need: wins.add(tuple(sorted(win)))
    return wins


BUCKET_OVERRIDE = {}   # filled from --buckets file: card -> bucket name (Phil's hand sorting wins over the rule)


def bucket(board, dealt):
    """flush > paired > straight > overcard > blank. board = root board cards, dealt = the new card."""
    if dealt in BUCKET_OVERRIDE: return BUCKET_OVERRIDE[dealt]
    br = [card(c)[0] for c in board]; bs = [card(c)[1] for c in board]
    r, s = card(dealt)
    if bs.count(s) >= 2: return "flush"
    if r in br: return "paired"
    if straight_windows(br + [r]) - straight_windows(br): return "straight"          # a 2-card straight becomes possible
    if straight_windows(br + [r], 4) - straight_windows(br, 4): return "straight"    # a 1-card straight becomes possible
    if r > max(br): return "overcard"
    return "blank"


# ---------- features ----------
def hand_features(hands, board_cards, dealt_cards, level):
    """hands: list of 'AhKd'. Returns a float32 matrix."""
    n = len(hands); cols = []
    h1 = np.array([card(h[:2]) for h in hands]); h2 = np.array([card(h[2:]) for h in hands])
    hi = np.maximum(h1[:, 0], h2[:, 0]); lo = np.minimum(h1[:, 0], h2[:, 0])
    def onehot(idx, k):
        m = np.zeros((n, k), np.float32); m[np.arange(n), idx] = 1; return m
    cols += [onehot(hi, 13), onehot(lo, 13), onehot(h1[:, 1], 4), onehot(h2[:, 1], 4),
             (h1[:, 1] == h2[:, 1])[:, None].astype(np.float32), (hi == lo)[:, None].astype(np.float32),
             (hi / 12)[:, None].astype(np.float32), (lo / 12)[:, None].astype(np.float32)]
    d = np.array([card(c) for c in dealt_cards])
    cols += [onehot(d[:, 0], 13), onehot(d[:, 1], 4)]
    if level in ("flags", "all", "rel"):
        b = [bucket(board_cards, c) for c in dealt_cards]
        for name in ["flush", "paired", "straight", "overcard", "blank"]:
            cols.append(np.array([x == name for x in b], np.float32)[:, None])
    if level in ("all", "rel"):
        br = np.array([card(c)[0] for c in board_cards]); bs = np.array([card(c)[1] for c in board_cards])
        full_r = np.concatenate([np.tile(br, (n, 1)), d[:, :1]], 1); full_s = np.concatenate([np.tile(bs, (n, 1)), d[:, 1:]], 1)
        def suit_count(hs):  # cards of suit hs on the full board
            return (full_s == hs[:, None]).sum(1)
        flush = ((h1[:, 1] == h2[:, 1]) & (suit_count(h1[:, 1]) >= 3)) | (suit_count(h1[:, 1]) >= 4) | (suit_count(h2[:, 1]) >= 4)
        pair1 = (full_r == h1[:, :1]).any(1); pair2 = (full_r == h2[:, :1]).any(1)
        top = full_r.max(1); toppair = (h1[:, 0] == top) | (h2[:, 0] == top)
        overpair = (hi == lo) & (hi > top)
        twopair_plus = pair1 & pair2 | ((hi == lo) & (pair1 | pair2))
        def has_straight(i):
            rs = set(full_r[i].tolist()) | {h1[i, 0], h2[i, 0]}
            if 12 in rs: rs = rs | {-1}
            return any(all((x in rs) for x in range(lo_, lo_ + 5)) for lo_ in range(-1, 9))
        straight = np.array([has_straight(i) for i in range(n)])
        for f in (flush, pair1 | pair2, toppair, overpair, twopair_plus, straight):
            cols.append(f.astype(np.float32)[:, None])
    if level == "rel":   # ranks relative to the board instead of absolute: "second-highest card", "pairs the middle card"
        above = lambda r: (full_r > r[:, None]).sum(1)                       # board cards above this rank (0-4)
        cols += [onehot(np.minimum(above(hi), 4), 5), onehot(np.minimum(above(lo), 4), 5)]
        srt = -np.sort(-full_r, 1)                                            # board ranks high to low
        for r in (hi, lo):                                                    # which board card it pairs: none, top, 2nd, 3rd, 4th
            hit = srt == r[:, None]; cols.append(onehot(np.where(hit.any(1), hit.argmax(1) + 1, 0), 5))
        br0 = np.array([card(c)[0] for c in board_cards])
        cols.append(onehot(np.minimum((br0[None, :] > d[:, :1]).sum(1), 3), 4))   # flop cards above the dealt card
        best = np.zeros(n, int)                                               # most cards of any 5-rank window held between hand and board
        for i in range(n):
            rs = set(full_r[i].tolist()) | {h1[i, 0], h2[i, 0]}
            if 12 in rs: rs = rs | {-1}
            best[i] = max(sum((x in rs) for x in range(lo_, lo_ + 5)) for lo_ in range(-1, 9))
        cols.append(onehot(np.clip(best - 2, 0, 3), 4))                       # <=2, 3, 4, 5 of a straight
        fl = np.maximum(suit_count(h1[:, 1]) + 1 + (h1[:, 1] == h2[:, 1]), suit_count(h2[:, 1]) + 1)
        cols.append(onehot(np.clip(fl - 2, 0, 3), 4))                         # <=2, 3, 4, 5 of a flush
        kick = np.where(pair1 & ~pair2, h2[:, 0], np.where(pair2 & ~pair1, h1[:, 0], -1))
        cols.append(((kick + 1) / 13)[:, None].astype(np.float32))           # kicker rank for one-pair hands (0 = no kicker)
    return np.concatenate(cols, 1)


# ---------- model ----------
class MLP:
    def __init__(self, d_in, widths, d_out, seed=0):
        rng = np.random.default_rng(seed); dims = [d_in] + widths + [d_out]
        self.W = [rng.normal(0, math.sqrt(2 / a), (a, b)).astype(np.float32) for a, b in zip(dims[:-1], dims[1:])]
        self.b = [np.zeros(b, np.float32) for b in dims[1:]]
        self.m = [np.zeros_like(w) for w in self.W + self.b]; self.v = [np.zeros_like(w) for w in self.W + self.b]; self.t = 0

    def forward(self, X):
        acts = [X]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = acts[-1] @ W + b
            acts.append(np.maximum(z, 0) if i < len(self.W) - 1 else z)
        return acts

    @staticmethod
    def masked_softmax(logits, mask):
        z = np.where(mask, logits, -1e9); z = z - z.max(1, keepdims=True)
        e = np.exp(z) * mask; return e / np.maximum(e.sum(1, keepdims=True), 1e-12)

    def step(self, X, T, mask, lr):
        acts = self.forward(X); P = self.masked_softmax(acts[-1], mask)
        g = (P - T) / len(X)                       # d(cross-entropy)/d logits
        grads_W, grads_b = [], []
        for i in range(len(self.W) - 1, -1, -1):
            grads_W.insert(0, acts[i].T @ g); grads_b.insert(0, g.sum(0))
            if i > 0: g = (g @ self.W[i].T) * (acts[i] > 0)
        self.t += 1; params = self.W + self.b; grads = grads_W + grads_b
        for k, (p, gr) in enumerate(zip(params, grads)):          # Adam
            self.m[k] = 0.9 * self.m[k] + 0.1 * gr; self.v[k] = 0.999 * self.v[k] + 0.001 * gr * gr
            mh = self.m[k] / (1 - 0.9 ** self.t); vh = self.v[k] / (1 - 0.999 ** self.t)
            p -= lr * mh / (np.sqrt(vh) + 1e-8)

    def predict(self, X, mask, bs=65536):
        return np.concatenate([self.masked_softmax(self.forward(X[i:i + bs])[-1], mask[i:i + bs]) for i in range(0, len(X), bs)])

    def n_params(self):
        return sum(w.size for w in self.W) + sum(b.size for b in self.b)


# ---------- scoring ----------
def scores(T, P, mask):
    eps = 1e-9; Tm = np.where(mask, T, 0); Pm = np.where(mask, P, 1)
    kl = (Tm * (np.log(Tm + eps) - np.log(Pm + eps))).sum(1)
    top1 = (np.where(mask, T, -1).argmax(1) == np.where(mask, P, -1).argmax(1))
    pure = ((T.max(1) >= 0.9) == (P.max(1) >= 0.9))
    return {"kl": float(kl.mean()), "top1": float(top1.mean()), "pure": float(pure.mean())}


def norm_board(s):
    """'Jh,9h,4c,2s' or 'Jh9h4c2s' or 'Jh 9h 4c 2s' -> 'Jh 9h 4c 2s'."""
    s = s.replace(",", "").replace(" ", "")
    return " ".join(s[i:i + 2] for i in range(0, len(s), 2))


def board_features(root, n, texture=False):
    """Only used when there is more than one board: which cards are on it, rank counts, suit pattern.
    texture adds the board's shape: paired, connectedness, high card class, broadway count."""
    cs = root.split(); v = np.zeros(52 + 13 + 4, np.float32)
    for c in cs:
        r, s = card(c); v[r * 4 + s] = 1; v[52 + r] += 1
    v[65 + max(sum(card(c)[1] == s for c in cs) for s in range(4)) - 1] = 1
    if texture:
        rs = sorted({card(c)[0] for c in cs}, reverse=True); t = np.zeros(19, np.float32)
        t[0] = len(rs) < len(cs)                                                     # paired
        t[1 + min(len(straight_windows(rs)), 4)] = 1                                 # straight windows with 3 board cards (0-4)
        t[6 + min(rs[0] - rs[-1], 12) // 3] = 1 if len(rs) > 1 else 0                # spread of the board, in bands of 3 ranks
        hc = rs[0]; t[11 + (0 if hc == 12 else 1 if hc == 11 else 2 if hc >= 9 else 3 if hc >= 7 else 4)] = 1   # A / K / Q-J / T-9 / 8 or lower
        t[16] = sum(card(c)[0] >= 8 for c in cs) / 3                                 # broadway cards (T or higher)
        t[17] = sum(card(c)[0] <= 4 for c in cs) / 3                                 # low cards (6 or lower)
        t[18] = (12 in rs) and any(r <= 3 for r in rs)                               # wheel cards with an ace
        v = np.concatenate([v, t])
    return np.tile(v, (n, 1))


def canon_map(root):
    """Suit relabelling for one board: board suits ordered by count then first appearance, then the rest."""
    s = [c[1] for c in root.split()]
    order = sorted(set(s), key=lambda x: (-s.count(x), s.index(x))) + [x for x in SUITS if x not in s]
    return str.maketrans({x: SUITS[i] for i, x in enumerate(order)})


def line_features(line, pot0, stack):
    """What the action line means in chips: street, bets so far, the price faced and the pot it is faced in."""
    toks = [t for t in str(line).split("|") if t and t != "nan"]
    street, pot, cur, turn, acted, nb, nb_prev, aggr, aggr_prev = 0, float(pot0), [0.0, 0.0], 0, 0, 0, 0, -1, -1
    for t in toks:
        kind = t.split()[0]
        if kind in ("BET", "RAISE"):
            cur[turn] = float(t.split()[1]); nb += 1; aggr = turn
        elif kind == "CALL" or (kind == "CHECK" and acted >= 1 and cur == [0.0, 0.0]):
            if kind == "CALL": cur[turn] = max(cur)
            pot += sum(cur); street += 1; cur, turn, acted, nb_prev, nb, aggr_prev, aggr = [0.0, 0.0], 0, 0, nb, 0, aggr, -1
            continue
        turn ^= 1; acted += 1
    now = pot + sum(cur); facing = max(cur) - cur[turn]; left = stack - (pot - pot0) / 2 - cur[turn]
    v = [street == 0, street == 1, turn, min(nb, 3) / 3, min(nb_prev, 3) / 3, facing / now, facing > 0,
         now / pot0 / 10, max(left, 0) / now / 10, aggr_prev == turn, aggr_prev == 1 - turn]
    return np.array(v, np.float32)


def card_twins(root, c):
    """Cards that are the same turn card as c on this board up to a suit relabelling (c included)."""
    b = set(root.split()); out = set()
    for pm in itertools.permutations(SUITS):
        t = str.maketrans(dict(zip(SUITS, pm)))
        if {x.translate(t) for x in b} == b: out.add(c.translate(t))
    return out


def canon_full_map(root, dealt, hand):
    """Full suit relabelling for one row: board suits as canon_map, then the dealt card's suit, then the hand's
    (higher card first), then the rest. Suit-swapped twins on the same board get the same labels."""
    s = [c[1] for c in root.split()]
    order = sorted(set(s), key=lambda x: (-s.count(x), s.index(x)))
    hi, lo = sorted([hand[:2], hand[2:]], key=lambda c: -RANKS.index(c[0]))
    for x in [dealt[1], hi[1], lo[1], *SUITS]:
        if x not in order: order.append(x)
    return str.maketrans({x: SUITS[i] for i, x in enumerate(order)})


def canon_hand(h):
    """Two cards in a fixed order: higher rank first, then suit."""
    return "".join(sorted([h[:2], h[2:]], key=lambda c: (-RANKS.index(c[0]), SUITS.index(c[1]))))


def canon_key(root, dealt, hand):
    """Root board, dealt card and hand after full relabelling: equal for suit-isomorphic twins."""
    t = canon_full_map(root, str(dealt), hand)
    return f"{root.translate(t)}|{str(dealt).translate(t)}|{canon_hand(hand.translate(t))}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows", nargs="+", help="one or more rows files from parse_dump.py (one per board)")
    ap.add_argument("--board", default="", help="optional: use only this root board, e.g. Jh,9h,4c,2s (default: every board in the files)")
    ap.add_argument("--holdout", default="within:2"); ap.add_argument("--features", default="all", choices=["raw", "flags", "all", "rel"])
    ap.add_argument("--size", default="small", choices=list(SIZES)); ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--limit", type=int, default=0, help="use only this many rows, sampled at random (speed / memory)")
    ap.add_argument("--per_board", type=int, default=0, help="keep this many random rows from each board as it is read (needed for ~10+ boards)")
    ap.add_argument("--val", type=int, default=0, help="also set aside this many boards (several boards) or cards (one board) as a validation set: tune on val, read test once")
    ap.add_argument("--log", default="results.csv"); ap.add_argument("--save_preds", default="")
    ap.add_argument("--save_model", default="", help="save the weights plus a sample of train and val rows (inputs, cards, line) to this .npz, for probe.py; no test rows")
    ap.add_argument("--save_rows", type=int, default=120000, help="--save_model: at most this many train rows and this many val rows")
    ap.add_argument("--ensemble", type=int, default=1, help="train N models (same split, different starting weights and shuffle order) and average their probabilities")
    ap.add_argument("--buckets", default="", help="csv with columns card,bucket: your own river sorting (overrides the rule; single board only)")
    ap.add_argument("--keep_uniform", action="store_true", help="keep uniform rows even when there is no in_range column (default without in_range: drop them)")
    ap.add_argument("--drop_uniform", action="store_true", help="drop uniform rows even when they are in range")
    ap.add_argument("--all_hands", action="store_true", help="keep hands the player never holds at the node (in_range == 0): 3x the rows, but decisions nobody faces")
    ap.add_argument("--canon", nargs="?", const="board", default="", choices=["board", "full"], help="suits don't matter: relabel suits on each board (most common board suit gets the same name everywhere); 'full' also orders the other suits by the dealt card and the hand, and the hand's two cards, so suit-swapped twins look identical")
    ap.add_argument("--augment", type=int, default=0, help="add N suit-shuffled copies of every training row (try without --canon, which undoes it)")
    ap.add_argument("--twins", action="store_true", help="card hold-outs: hide each hidden or validation card together with its suit twins on that board")
    ap.add_argument("--board_tex", action="store_true", help="several boards: add the board's texture (paired, connectedness, high card, broadway count)")
    ap.add_argument("--line_feats", action="store_true", help="add the action line as numbers: street, bets so far, price faced, pot, stack-to-pot")
    ap.add_argument("--pot", type=float, default=50); ap.add_argument("--stack", type=float, default=200)
    ap.add_argument("--iso_targets", action="store_true", help="train on the twin-averaged targets (iso_slot_* columns from presample_iso.py); val and test are still scored on the raw targets")
    a = ap.parse_args()
    if a.save_model and a.ensemble > 1: sys.exit("--save_model saves one network; drop --ensemble")
    t0 = time.time()
    if a.buckets:
        bk = pd.read_csv(a.buckets); BUCKET_OVERRIDE.update(dict(zip(bk["card"].str.strip(), bk["bucket"].str.strip())))
        print(f"bucket override from {a.buckets}: {len(BUCKET_OVERRIDE)} cards")
    if len(a.rows) > 8 and not a.per_board and not a.board:
        print(f"note: {len(a.rows)} files and no --per_board; each board is ~0.5-1M rows, so this may not fit in memory. Try --per_board 30000.")
    frames, n_uniform, n_range = [], 0, 0
    for k, f in enumerate(a.rows):
        d = pd.read_csv(f)
        if "in_range" in d and not a.all_hands:  # the player never holds the hand here: not a decision he faces, drop
            n0 = len(d); d = d[d["in_range"] > 0]; n_range += n0 - len(d)
            if a.drop_uniform and "uniform" in d: n0 = len(d); d = d[d["uniform"] == 0]; n_uniform += n0 - len(d)
        elif "uniform" in d and not a.keep_uniform:
            n0 = len(d); d = d[d["uniform"] == 0]; n_uniform += n0 - len(d)
        if a.per_board and len(d) > a.per_board: d = d.sample(a.per_board, random_state=a.seed + k)
        frames.append(d)
        if len(a.rows) > 20 and (k + 1) % 20 == 0: print(f"  read {k + 1}/{len(a.rows)} files ({time.time() - t0:.0f}s)")
    df = pd.concat(frames, ignore_index=True); del frames
    print(f"{len(a.rows)} file(s): {len(df):,} rows" + (f" ({a.per_board:,} per board)" if a.per_board else "")
          + (f", dropped {n_range:,} rows where the player never holds the hand" if n_range else "") + (f", dropped {n_uniform:,} uniform rows" if n_uniform else ""))
    # root board = the board the solve started from (board minus the dealt card)
    combos = df[["board", "dealt"]].drop_duplicates()
    rmap = {(b, d): " ".join(c for c in b.split() if c not in set(str(d).split())) for b, d in zip(combos["board"], combos["dealt"])}
    df["root"] = [rmap[(b, d)] for b, d in zip(df["board"], df["dealt"])]
    if a.board:
        df = df[df["root"] == norm_board(a.board)].reset_index(drop=True)
        if len(df) == 0: sys.exit(f"no rows for board {norm_board(a.board)}")
    if a.limit and a.limit < len(df): df = df.sample(a.limit, random_state=a.seed).reset_index(drop=True)
    roots = sorted(df["root"].unique()); multi = len(roots) > 1
    if multi and a.buckets: sys.exit("--buckets is a single-board option (a card's bucket depends on the board); add --board")
    pairs = df[["root", "dealt"]].drop_duplicates().sort_values(["root", "dealt"]).reset_index(drop=True)
    pairs["bucket"] = [bucket(r.split(), d) for r, d in zip(pairs["root"], pairs["dealt"])]
    bmap = {(r, d): b for r, d, b in zip(pairs["root"], pairs["dealt"], pairs["bucket"])}
    df["bucket"] = [bmap[(r, d)] for r, d in zip(df["root"], df["dealt"])]
    names = ["flush", "paired", "straight", "overcard", "blank"] + sorted(set(BUCKET_OVERRIDE.values()) - {"flush", "paired", "straight", "overcard", "blank"})
    by_board = {r: {b: pairs[(pairs["root"] == r) & (pairs["bucket"] == b)]["dealt"].tolist() for b in names} for r in roots}
    for r in roots:
        print(f"board {r}: " + ("" if multi else "\n") + ("  ".join(f"{b} {len(v)}" for b, v in by_board[r].items()) if multi else
              "\n".join(f"  {b:<9} {len(v):>2}  {' '.join(v)}" for b, v in by_board[r].items())))

    kind, _, arg = a.holdout.partition(":"); rng = np.random.default_rng(a.seed)
    if kind == "within":
        hidden = [(r, c) for r in roots for b, v in by_board[r].items() for c in rng.choice(v, min(int(arg or 2), len(v)), replace=False)]
    elif kind == "bucket":
        hidden = [(r, c) for r in roots for c in by_board[r][arg]]
    elif kind == "random":
        k = rng.choice(len(pairs), int(arg), replace=False); hidden = [(pairs["root"][i], pairs["dealt"][i]) for i in sorted(k)]
    elif kind == "cards":
        want = {c.strip() for c in arg.split(",")}; hidden = [(r, d) for r, d in zip(pairs["root"], pairs["dealt"]) if d in want]
    elif kind == "board":
        want = {norm_board(x) for x in arg.split("+")}; missing = want - set(roots)
        if missing: sys.exit(f"board(s) not in the data: {missing}; have: {roots}")
        hidden = [(r, d) for r, d in zip(pairs["root"], pairs["dealt"]) if r in want]
    elif kind == "boards":
        if int(arg) >= len(roots): sys.exit(f"only {len(roots)} boards in the data; hide fewer")
        want = set(rng.choice(roots, int(arg), replace=False)); kind = "board"
        hidden = [(r, d) for r, d in zip(pairs["root"], pairs["dealt"]) if r in want]
    else:
        hidden = []
    if a.twins and kind != "board":   # a hidden card's twins would teach the model its answer: hide them too
        hidden = sorted({(r, t) for r, c in hidden for t in card_twins(r, c)})
    hkeys = {r + "|" + d for r, d in hidden}
    test = (df["root"] + "|" + df["dealt"]).isin(hkeys).values
    val = np.zeros(len(df), bool)
    if a.val:
        if multi:
            left = [r for r in roots if r not in {h[0] for h in hidden}]
            if a.val >= len(left): sys.exit(f"--val {a.val}: only {len(left)} boards left after the test split")
            vb = set(rng.choice(left, a.val, replace=False)); val = df["root"].isin(vb).values & ~test
            print(f"validation boards ({len(vb)}): {', '.join(sorted(v.replace(' ', '') for v in vb))}")
        else:
            left = [d for r, d in zip(pairs["root"], pairs["dealt"]) if (r, d) not in set(hidden)]
            vc = set(rng.choice(left, min(a.val, len(left) - 1), replace=False))
            if a.twins: vc = {t for c in vc for r in roots for t in card_twins(r, c)} - {c for _, c in hidden}
            val = df["dealt"].isin(vc).values & ~test
            print(f"validation cards ({len(vc)}): {' '.join(sorted(vc))}")
    train = ~test & ~val
    if a.augment:   # extra copies of the training rows with the four suits shuffled (board, turn card and hand together)
        perms = list(itertools.permutations(SUITS)); copies = []
        for k in range(a.augment):
            c = df[train].copy(); pick = rng.integers(len(perms), size=len(c))
            for j, pm in enumerate(perms):
                m = pick == j
                if not m.any(): continue
                t = str.maketrans(dict(zip(SUITS, pm)))
                for col in ("board", "root", "dealt", "hand"): c.loc[m, col] = c.loc[m, col].astype(str).str.translate(t)
            copies.append(c)
        n0 = len(df); df = pd.concat([df] + copies, ignore_index=True); extra = len(df) - n0
        train = np.concatenate([train, np.ones(extra, bool)]); val = np.concatenate([val, np.zeros(extra, bool)]); test = np.concatenate([test, np.zeros(extra, bool)])
        print(f"augment: {extra:,} suit-shuffled copies of training rows")
    if kind == "board":
        desc = f"hidden boards ({len(want)}): {', '.join(sorted(w.replace(' ', '') for w in want))}"
    elif multi:
        desc = f"hidden rivers: {len(hidden)} across {len({r for r, _ in hidden})} boards"
    else:
        desc = f"hidden cards ({len(hidden)}): {' '.join(c for _, c in hidden)}"
    print(f"{desc}   train rows {train.sum():,}" + (f"   val rows {val.sum():,}" if a.val else "") + f"   test rows {test.sum():,}")
    if train.sum() == 0 or test.sum() == 0: sys.exit("nothing to train on or nothing to test on: change --holdout")

    # targets and legal-action mask
    T = df[["slot_" + s for s in SLOTS]].values.astype(np.float32); mask = ~np.isnan(T); T = np.nan_to_num(T)
    if a.iso_targets:   # training rows learn the mean over their suit-isomorphic twins; val/test keep the raw solver targets
        if "iso_slot_check" not in df: sys.exit("--iso_targets needs iso_slot_* columns: make the sample with presample_iso.py")
        Ti = np.nan_to_num(df[["iso_slot_" + s for s in SLOTS]].values.astype(np.float32)); T[train] = Ti[train]; del Ti
    # features, built one board at a time
    parts = []
    for r in sorted(df["root"].unique()):
        sel = np.where(df["root"].values == r)[0]
        hands, dealts, rr = df["hand"].values[sel].tolist(), df["dealt"].values[sel].tolist(), r
        if a.canon == "full":   # per row: board suits as below, then the dealt card's and the hand's; hand cards in a fixed order
            maps = [canon_full_map(r, d, h) for d, h in zip(dealts, hands)]
            hands = [canon_hand(h.translate(t)) for h, t in zip(hands, maps)]; dealts = [d.translate(t) for d, t in zip(dealts, maps)]; rr = r.translate(canon_map(r))
        elif a.canon:   # same relabelling for the board, the hands and the dealt card; buckets and made hands don't change
            t = canon_map(r); hands = [h.translate(t) for h in hands]; dealts = [d.translate(t) for d in dealts]; rr = r.translate(t)
        f = hand_features(hands, rr.split(), dealts, a.features)
        if multi: f = np.concatenate([f, board_features(rr, len(sel), a.board_tex)], 1)
        parts.append((sel, f))
    X_cards = np.zeros((len(df), parts[0][1].shape[1]), np.float32)
    for sel, f in parts: X_cards[sel] = f
    del parts
    line_idx = pd.Categorical(df["line"].astype(str) + "@" + df["player"].astype(str)); L = np.zeros((len(df), len(line_idx.categories)), np.float32)
    L[np.arange(len(df)), line_idx.codes] = 1
    X = np.concatenate([X_cards, L], 1); del X_cards, L
    if a.line_feats:   # the same line as numbers: street, bets, price faced, pot and stack-to-pot
        lf = np.stack([line_features(c.split("@")[0], a.pot, a.stack) for c in line_idx.categories])
        X = np.concatenate([X, lf[line_idx.codes]], 1)
    print(f"features: {X.shape[1]} ({'cards + board + ' if multi else 'cards + '}line/player{(', suits relabelled' + (' (full)' if a.canon == 'full' else '')) if a.canon else ''})   memory {X.nbytes / 1e9:.1f} GB")

    # baselines: same node on the same board; falls back to the same node on other boards (a hidden board)
    node_key = df["line"].astype(str) + "@" + df["player"].astype(str)
    pooled = pd.DataFrame(T[train]).groupby(node_key[train].values).mean()
    P_node = pooled.reindex(node_key.values).values.astype(np.float32)
    if multi:
        nb_key = df["root"] + "#" + node_key
        per_board = pd.DataFrame(T[train]).groupby(nb_key[train].values).mean()
        P_nb = per_board.reindex(nb_key.values).values.astype(np.float32); ok = ~np.isnan(P_nb[:, 0]); P_node[ok] = P_nb[ok]
    hb_key = df["root"] + "#" + node_key + "#" + df["hand"] + "#" + df["bucket"]
    hb_avg = pd.DataFrame(T[train]).groupby(hb_key[train].values).mean()
    P_hb = hb_avg.reindex(hb_key.values).values.astype(np.float32); miss = np.isnan(P_hb[:, 0]); P_hb[miss] = P_node[miss]
    def renorm(P): P = np.where(mask, P, 0); return P / np.maximum(P.sum(1, keepdims=True), 1e-9)
    P_node, P_hb = renorm(P_node), renorm(P_hb)

    # train
    n_ens = max(a.ensemble, 1); mname = f"mlp_{a.size}_{a.features}" + (f"_ens{n_ens}" if n_ens > 1 else "")
    n_params = MLP(X.shape[1], SIZES[a.size], len(SLOTS), a.seed).n_params() * n_ens
    print(f"model {a.size} {SIZES[a.size]}{f' x {n_ens} seeds' if n_ens > 1 else ''} = {n_params:,} parameters; training {a.epochs} epochs")
    P = 0
    for e in range(n_ens):   # member 0 is exactly the single model; the others change only the starting weights and shuffle order
        ms = a.seed + 1000 * e; mrng = rng if e == 0 else np.random.default_rng(ms)
        model = MLP(X.shape[1], SIZES[a.size], len(SLOTS), ms); idx = np.where(train)[0]
        for ep in range(a.epochs):
            mrng.shuffle(idx); lr = a.lr * (0.5 ** (ep / max(a.epochs - 1, 1)))
            for i in range(0, len(idx), a.batch):
                j = idx[i:i + a.batch]; model.step(X[j], T[j], mask[j], lr)
            P_tr = model.predict(X[idx[:200000]], mask[idx[:200000]]); s = scores(T[idx[:200000]], P_tr, mask[idx[:200000]])
            print(f"  epoch {ep + 1}{f' (member {e + 1})' if n_ens > 1 else ''}: train kl {s['kl']:.4f}  top1 {s['top1']:.3f}   ({time.time() - t0:.0f}s)")
        Pe = model.predict(X, mask); P = P + Pe / n_ens
        if n_ens > 1 and val.any():
            s = scores(T[val], Pe[val], mask[val]); print(f"  member {e + 1} (model seed {ms}): val kl {s['kl']:.4f}  top1 {s['top1']:.3f}")

    # report: overall, then by bucket, then (several boards) by board
    rows_out = []
    def report(name, Pm):
        for split, sel in [("train", train), ("val", val), ("test", test)]:
            if sel.sum() == 0: continue
            s = scores(T[sel], Pm[sel], mask[sel]); rows_out.append((name, split, "all", int(sel.sum()), s))
            if split == "test":
                for b in names:
                    sb = sel & (df["bucket"].values == b)
                    if sb.sum(): rows_out.append((name, split, b, int(sb.sum()), scores(T[sb], Pm[sb], mask[sb])))
                if multi and len(test_roots) <= 12:
                    for r in test_roots:
                        sb = sel & (df["root"].values == r)
                        rows_out.append((name, split, r.replace(" ", ""), int(sb.sum()), scores(T[sb], Pm[sb], mask[sb])))
    test_roots = sorted(set(df["root"].values[test]))
    report("node_avg", P_node); report("hand_bucket_avg", P_hb); report(mname, P)
    print(f"\n{'model':<24}{'split':<7}{'slice':<11}{'rows':>10}{'kl':>9}{'top1':>8}{'pure':>8}")
    for name, split, b, n, s in rows_out:
        print(f"{name:<24}{split:<7}{b:<11}{n:>10,}{s['kl']:>9.4f}{s['top1']:>8.3f}{s['pure']:>8.3f}")
    if multi and len(test_roots) > 1:   # the honest sample size is the number of hidden boards: show the spread and the wins
        per = {}
        for name, Pm in [("node_avg", P_node), ("hand_bucket_avg", P_hb), (mname, P)]:
            per[name] = np.array([scores(T[test & (df["root"].values == r)], Pm[test & (df["root"].values == r)], mask[test & (df["root"].values == r)])["kl"] for r in test_roots])
        m = mname; wins = int((per[m] < per["node_avg"]).sum())
        print(f"\nper hidden board ({len(test_roots)} boards), KL:")
        for name, v in per.items():
            print(f"  {name:<22} mean {v.mean():.4f}   median {np.median(v):.4f}   best {v.min():.4f}   worst {v.max():.4f}")
        print(f"  model beats node_avg on {wins} of {len(test_roots)} hidden boards")
        if len(test_roots) > 12:
            worst = [test_roots[i].replace(' ', '') for i in np.argsort(per[m] - per["node_avg"])[-3:][::-1]]
            print(f"  hardest boards for the model (vs node_avg): {', '.join(worst)}")
    test_all = [r for r in rows_out if r[1] == "test" and r[2] == "all"]
    import csv
    new = not os.path.exists(a.log) or os.path.getsize(a.log) == 0
    with open(a.log, "a", newline="") as f:
        w = csv.writer(f)
        if new: w.writerow(["time", "holdout", "features", "size", "epochs", "params", "train_rows", "test_rows", "model", "test_kl", "test_top1", "test_pure", "val_kl"])
        val_kl = {r[0]: r[4]["kl"] for r in rows_out if r[1] == "val" and r[2] == "all"}
        hold = a.holdout + (f" [{len(roots)} boards]" if multi else "") + ({"board": " canon", "full": " canon:full"}.get(a.canon, "")) + (" iso_targets" if a.iso_targets else "") + (f" augment:{a.augment}" if a.augment else "") + (" twins" if a.twins else "") + (" board_tex" if a.board_tex else "") + (" line_feats" if a.line_feats else "") + (" all_hands" if a.all_hands else "")
        for name, _, _, n, s in test_all:
            w.writerow([time.strftime('%Y-%m-%d %H:%M'), hold, a.features, a.size, a.epochs, n_params, int(train.sum()), n, name, f"{s['kl']:.4f}", f"{s['top1']:.3f}", f"{s['pure']:.3f}", f"{val_kl[name]:.4f}" if name in val_kl else ""])
    if a.save_preds:
        out = df[["root", "dealt", "bucket", "line", "player", "hand", "actions"]].copy()
        for k, s in enumerate(SLOTS): out["solver_" + s] = np.where(mask[:, k], T[:, k], np.nan); out["model_" + s] = np.where(mask[:, k], P[:, k], np.nan)
        out["hidden"] = test; out.to_csv(a.save_preds, index=False); print("predictions ->", a.save_preds)
    if a.save_model:   # weights + sampled train/val rows (never test) so probes see exactly the model's inputs
        keep = {}
        for split, sel in [("train", np.where(train)[0]), ("val", np.where(val)[0])]:
            j = np.sort(rng.choice(sel, min(a.save_rows, len(sel)), replace=False)) if len(sel) else sel
            keep[split] = j
            keep.update({f"{split}_X": X[j], f"{split}_P": P[j], f"{split}_T": T[j], f"{split}_mask": mask[j]})
            for c in ("board", "root", "dealt", "hand", "line"): keep[f"{split}_{c}"] = np.asarray(df[c].astype(str).values[j], dtype=str)
            keep[f"{split}_player"] = df["player"].values[j]
        del keep["train"], keep["val"]
        np.savez_compressed(a.save_model, widths=np.array(SIZES[a.size]), n_layers=len(model.W), seed=a.seed, flags=" ".join(sys.argv[1:]),
                            **{f"W{i}": w for i, w in enumerate(model.W)}, **{f"b{i}": b for i, b in enumerate(model.b)}, **keep)
        print("model ->", a.save_model)
    print(f"done in {time.time() - t0:.0f}s; appended to {a.log}")


if __name__ == "__main__":
    main()
