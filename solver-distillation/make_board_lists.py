"""Write long random board lists for an overnight run: boards_flop_long.txt and boards_turn_long.txt.

  python make_board_lists.py --flops 300 --turns 3000

The hand-picked 10 come first (main board first), then random boards in random order, with no two boards
the same up to suit relabelling (Ks7d2c and Kh7s2d are the same spot). Because the order is random, whatever
the loop finishes overnight is a random sample of boards, wherever it stops.
"""
import argparse, itertools, random
RANKS = "23456789TJQKA"; SUITS = "cdhs"
DECK = [r + s for r in RANKS for s in SUITS]
PERMS = [dict(zip(SUITS, p)) for p in itertools.permutations(SUITS)]


def canon(cards):
    """Same key for boards that differ only by suit names (order of cards ignored)."""
    return min(tuple(sorted(c[0] + p[c[1]] for c in cards)) for p in PERMS)


def picked(path, n):
    out = []
    for l in open(path):
        b = l.split("#")[0].strip()
        if b: out.append(b.split(","))
    return [b[:n] for b in out]


ap = argparse.ArgumentParser(); ap.add_argument("--flops", type=int, default=300); ap.add_argument("--turns", type=int, default=3000)
ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
rng = random.Random(a.seed)
for n, total, src, dst in [(3, a.flops, "boards_flop.txt", "boards_flop_long.txt"), (4, a.turns, "boards.txt", "boards_turn_long.txt")]:
    boards, seen = [], set()
    for b in picked(src, n):
        k = canon(b)
        if k not in seen: seen.add(k); boards.append(b)
    while len(boards) < total:
        b = rng.sample(DECK, n)
        if n == 3: b = sorted(b, key=lambda c: -RANKS.index(c[0]))   # flops read high to low
        k = canon(b)
        if k not in seen: seen.add(k); boards.append(b)
    with open(dst, "w") as f:
        f.write(f"# {len(boards)} {'flops' if n == 3 else 'turns'}: the 10 hand-picked boards first, then random ones (no suit-duplicates), random order.\n")
        f.write("# The loop works top to bottom, so wherever it stops you have the main board + a random sample.\n")
        for b in boards: f.write(",".join(b) + "\n")
    print(f"{dst}: {len(boards)} boards")
