"""Turn a TexasSolver dump into a flat table: one row per (board, action line, player, hand).

Usage:  python parse_dump.py output_result.json rows.parquet [--street last|all]

The dump is a tree. Action nodes carry `strategy.strategy[hand] = [p(action) ...]` and
`strategy.actions`. Chance nodes carry `deal_cards[card] = subtree`. We walk it, tracking the
cards dealt so far and the actions taken so far.

Columns written:
  board      all board cards including dealt ones, e.g. "Qs Jh 2h 7c"
  dealt      the card(s) dealt by chance nodes on this path ("" at the root street)
  street     number of board cards at this node (3 flop, 4 turn, 5 river)
  line       actions on the path, "|"-joined, e.g. "CHECK|BET 12.0"
  player     0 = ip, 1 = oop as the solver labels them
  hand       e.g. "AhKd"
  actions    the node's legal actions, "|"-joined, in solver order
  p0..p3     probability of each legal action, in that order (NaN when fewer actions)
  slot_*     the same probabilities placed in fixed slots: check, call, fold, bet_s, bet_b, raise_s, raise_b
             (bet_s = smallest bet, bet_b = largest; same for raises; NaN = not legal here)
  uniform    1 when every action has the same probability (to 1e-6). Usually a hand the player never holds here,
             so the solver never updated it; could in principle be a real mix, so it is only a flag.
  in_range   (with --config) the acting player's range weight for the hand; 0 = he never holds it at this node.
             train.py drops in_range == 0 rows and keeps everything else. Without --config it drops uniform rows instead.

Hands that share a card with the board are dropped (the solver prints junk for them), and so are
dealt cards that are already on the board (the shipped isomorphism sample has two).
A dealt card whose rows are ALL uniform was never solved (happens with set_use_isomorphism 1): it is
dropped and reported. Solve with set_use_isomorphism 0 to get every river.
"""
import json, sys, math, argparse
import pandas as pd

SLOTS = ["check", "call", "fold", "bet_s", "bet_b", "raise_s", "raise_b"]


def slot_map(actions):
    """Map a node's action names to fixed slots."""
    bets = sorted([a for a in actions if a.startswith("BET")], key=lambda a: float(a.split()[1]))
    raises = sorted([a for a in actions if a.startswith("RAISE")], key=lambda a: float(a.split()[1]))
    m = {}
    for a in actions:
        if a == "CHECK": m[a] = "check"
        elif a == "CALL": m[a] = "call"
        elif a == "FOLD": m[a] = "fold"
        elif a in bets: m[a] = "bet_s" if a == bets[0] and len(bets) > 1 else "bet_b"
        elif a in raises: m[a] = "raise_s" if a == raises[0] and len(raises) > 1 else "raise_b"
    return m


IMPOSSIBLE = set()   # dealt cards that are already on the board (seen in isomorphism dumps): dropped
RANKS = "23456789TJQKA"; SUITS = "cdhs"


def parse_range(s):
    """TexasSolver range string -> {hand like 'AhKd': weight}. Mirrors PrivateRangeConverter.cpp:
    'AA' pairs, 'AKs' suited, 'AKo' offsuit, 'KQ' both, 'AhKh' one exact combo, ':0.5' weight, weight <= 0.005 skipped."""
    w = {}
    def put(c1, c2, wt):
        w[c1 + c2] = wt; w[c2 + c1] = wt
    for tok in s.split(","):
        tok = tok.strip()
        if not tok: continue
        hand, _, wt = tok.partition(":"); wt = float(wt) if wt else 1.0
        if wt <= 0.005: continue
        if len(hand) == 4:
            put(hand[:2], hand[2:], wt); continue
        r1, r2 = hand[0], hand[1]; kind = hand[2] if len(hand) == 3 else ("p" if r1 == r2 else "b")
        if kind in ("s",):
            for x in SUITS: put(r1 + x, r2 + x, wt)
        if kind in ("o", "b", "p"):
            for i, x in enumerate(SUITS):
                for j, y in enumerate(SUITS):
                    if x == y or (r1 == r2 and j <= i): continue
                    put(r1 + x, r2 + y, wt)
        if kind == "b":
            for x in SUITS: put(r1 + x, r2 + x, wt)
    return w


def read_config_ranges(path):
    """player 0 = ip, player 1 = oop (the root node of a flop/turn dump has player 1 and acts first)."""
    ip = oop = None
    for l in open(path):
        if l.startswith("set_range_ip "): ip = parse_range(l.split(" ", 1)[1])
        if l.startswith("set_range_oop "): oop = parse_range(l.split(" ", 1)[1])
    if ip is None or oop is None: raise SystemExit(f"{path}: need both set_range_ip and set_range_oop")
    return {0: ip, 1: oop}


def walk(node, board, dealt, line, rows, want):
    if "deal_cards" in node:
        for card, sub in node["deal_cards"].items():
            if card in board:
                IMPOSSIBLE.add(card); continue
            walk(sub, board + [card], dealt + [card], line, rows, want)
        return
    strat = node.get("strategy")
    if strat and (want == "all" or len(board) == want):
        actions = strat["actions"]
        smap = slot_map(actions)
        bset = set(board)
        for hand, probs in strat["strategy"].items():
            if hand[:2] in bset or hand[2:] in bset:
                continue                                   # hand shares a card with the board: impossible, solver leaves junk
            n = len(probs)
            row = {"board": " ".join(board), "dealt": " ".join(dealt), "street": len(board),
                   "line": "|".join(line), "player": node.get("player"), "hand": hand,
                   "actions": "|".join(actions),
                   "uniform": int(all(abs(q - 1.0 / n) < 1e-6 for q in probs))}   # 1 = never updated (unreached/unsolved)
            for i in range(4):
                row[f"p{i}"] = probs[i] if i < len(probs) else math.nan
            for s in SLOTS:
                row["slot_" + s] = math.nan
            for a, p in zip(actions, probs):
                row["slot_" + smap[a]] = p
            rows.append(row)
    for action, sub in node.get("childrens", {}).items():
        walk(sub, board, dealt, line + [action], rows, want)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump"); ap.add_argument("out")
    ap.add_argument("--board", default="", help="the starting board of the solve, e.g. 'Jh,9h,4c,2s' (the dump doesn't store it)")
    ap.add_argument("--street", default="last", help="'last' = deepest street in the dump, 'all', or a number of board cards")
    ap.add_argument("--sample", type=int, default=0, help="keep only this many random rows (saves disk when solving thousands of boards)")
    ap.add_argument("--config", default="", help="the solver config used for this solve: adds in_range = the acting player's weight for the hand (0 = he never holds it here)")
    a = ap.parse_args()
    tree = json.loads(open(a.dump).read().replace('"dealcards"', '"deal_cards"'))   # newer solver builds name chance children "dealcards"
    # find the deepest street present
    depth = [0]
    def probe(n, k):
        depth[0] = max(depth[0], k)
        if "deal_cards" in n:
            for s in n["deal_cards"].values(): probe(s, k + 1)
        for s in n.get("childrens", {}).values(): probe(s, k)
    probe(tree, 0)
    root_board = [c.strip() for c in a.board.split(",") if c.strip()]
    want = "all" if a.street == "all" else (len(root_board) + depth[0] if a.street == "last" else int(a.street))
    rows = []
    walk(tree, root_board, [], [], rows, want)
    df = pd.DataFrame(rows)
    if IMPOSSIBLE:
        print(f"WARNING: the dump deals {len(IMPOSSIBLE)} card(s) already on the board, dropped: {' '.join(sorted(IMPOSSIBLE))} "
              "(an isomorphism artefact; solve with set_use_isomorphism 0)")
    per_card = df.groupby("dealt")["uniform"].mean()
    unsolved = per_card[per_card > 0.999].index.tolist()
    if unsolved:
        print(f"WARNING: {len(unsolved)} dealt card(s) have only uniform strategies (never solved) and are dropped: {' '.join(unsolved)}")
        df = df[~df["dealt"].isin(unsolved)]
    if a.config:
        ranges = read_config_ranges(a.config)
        df["in_range"] = [ranges[int(p)].get(h, 0.0) for p, h in zip(df["player"], df["hand"])]
        zero = df["in_range"] == 0; uni = df["uniform"] == 1
        print(f"in_range from {a.config}: {int(zero.sum()):,} rows where the player never holds the hand "
              f"({int((zero & uni).sum()):,} of them uniform); {int((uni & ~zero).sum()):,} uniform rows ARE in range (kept by train.py)")
        print(f"uniform rows flagged: {int(df['uniform'].sum()):,} of {len(df):,}   (train.py drops in_range == 0 rows, keeps the rest)")
    else:
        print(f"uniform rows flagged (no --config, so train.py drops them): {int(df['uniform'].sum()):,} of {len(df):,}")
    if a.sample and len(df) > a.sample:
        df = df[df["in_range"] > 0] if "in_range" in df else df[df["uniform"] == 0]
        df = df.sample(min(a.sample, len(df)), random_state=0); print(f"sampled {len(df):,} rows (--sample)")
    if a.out.endswith(".parquet"):
        try:
            df.to_parquet(a.out, index=False)
        except Exception:
            a.out = a.out[:-8] + ".csv.gz"; df.to_csv(a.out, index=False)
    else:
        df.to_csv(a.out, index=False)
    print(f"{len(df):,} rows, {df['dealt'].nunique()} dealt cards, {df['hand'].nunique()} hands, "
          f"{df.groupby(['dealt','line','player']).ngroups:,} decision nodes -> {a.out}")
    print("action sets:", df["actions"].value_counts().head(6).to_dict())


if __name__ == "__main__":
    main()
