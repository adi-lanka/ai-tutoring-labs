"""Write a TexasSolver console config for ONE turn spot, every river solved.

Usage:
  python make_config.py --board Jh,9h,4c,2s --out spot.txt --dump dump.json
  python make_config.py --board Jh,9h,4c,2s --pot 100 --stack 175 --bet 66 --raise 60 --accuracy 0.3 --threads 8

Then:  ./console_solver -i spot.txt        (from the solver's install folder)

Defaults are deliberately small: one bet size per street, one raise size, all-in, isomorphism OFF so the
dump holds all 48 river cards (with it on, suit-equivalent rivers are folded together and the parser
would see ~36). dump_rounds 2 = write turn and river nodes (that's the whole tree for a turn solve).
Ranges default to the ones in TexasSolver's own sample (IP = a raiser's range, OOP = a caller's range).
Change --range_ip / --range_oop to anything in the solver's range syntax, e.g. "AA,KK,AKs:0.5".
"""
import argparse

SAMPLE_IP = ("AA,KK,QQ,JJ,TT,99:0.75,88:0.75,77:0.5,66:0.25,55:0.25,AK,AQs,AQo:0.75,AJs,AJo:0.5,ATs:0.75,A6s:0.25,"
             "A5s:0.75,A4s:0.75,A3s:0.5,A2s:0.5,KQs,KQo:0.5,KJs,KTs:0.75,K5s:0.25,K4s:0.25,QJs:0.75,QTs:0.75,Q9s:0.5,"
             "JTs:0.75,J9s:0.75,J8s:0.75,T9s:0.75,T8s:0.75,T7s:0.75,98s:0.75,97s:0.75,96s:0.5,87s:0.75,86s:0.5,85s:0.5,"
             "76s:0.75,75s:0.5,65s:0.75,64s:0.5,54s:0.75,53s:0.5,43s:0.5")
SAMPLE_OOP = ("QQ:0.5,JJ:0.75,TT,99,88,77,66,55,44,33,22,AKo:0.25,AQs,AQo:0.75,AJs,AJo:0.75,ATs,ATo:0.75,A9s,A8s,A7s,"
              "A6s,A5s,A4s,A3s,A2s,KQ,KJ,KTs,KTo:0.5,K9s,K8s,K7s,K6s,K5s,K4s:0.5,K3s:0.5,K2s:0.5,QJ,QTs,Q9s,Q8s,Q7s,JTs,"
              "JTo:0.5,J9s,J8s,T9s,T8s,T7s,98s,97s,96s,87s,86s,76s,75s,65s,64s,54s,53s,43s")

ap = argparse.ArgumentParser()
ap.add_argument("--board", required=True, help="4 cards, e.g. Jh,9h,4c,2s (3 cards also works: flop solve, turn cards dumped)")
ap.add_argument("--pot", type=float, default=50); ap.add_argument("--stack", type=float, default=200)
ap.add_argument("--bet", default="50", help="bet size(s) in % of pot, comma-separated, e.g. 50 or 33,75")
ap.add_argument("--raise_", "--raise", dest="raise_", default="60", help="raise size(s) in % of pot")
ap.add_argument("--allin_threshold", type=float, default=0.67)
ap.add_argument("--range_ip", default=SAMPLE_IP); ap.add_argument("--range_oop", default=SAMPLE_OOP)
ap.add_argument("--threads", type=int, default=8); ap.add_argument("--accuracy", type=float, default=0.5)
ap.add_argument("--iterations", type=int, default=200); ap.add_argument("--iso", type=int, default=0)
ap.add_argument("--dump", default="dump.json"); ap.add_argument("--dump_rounds", type=int, default=2)
ap.add_argument("--out", default="spot.txt")
a = ap.parse_args()

board = [c.strip() for c in a.board.split(",")]
streets = {3: ["flop", "turn", "river"], 4: ["turn", "river"], 5: ["river"]}[len(board)]
lines = [f"set_pot {a.pot:g}", f"set_effective_stack {a.stack:g}", f"set_board {','.join(board)}",
         f"set_range_ip {a.range_ip}", f"set_range_oop {a.range_oop}"]
for who in ("oop", "ip"):
    for st in streets:
        lines += [f"set_bet_sizes {who},{st},bet,{a.bet}", f"set_bet_sizes {who},{st},raise,{a.raise_}", f"set_bet_sizes {who},{st},allin"]
lines += [f"set_allin_threshold {a.allin_threshold:g}", "build_tree", f"set_thread_num {a.threads}",
          f"set_accuracy {a.accuracy:g}", f"set_max_iteration {a.iterations}", "set_print_interval 10",
          f"set_use_isomorphism {a.iso}", "start_solve", f"set_dump_rounds {a.dump_rounds}", f"dump_result {a.dump}"]
open(a.out, "w").write("\n".join(lines) + "\n")
print(f"wrote {a.out}: {len(board)}-card board {' '.join(board)}, streets {'/'.join(streets)}, bet {a.bet}% raise {a.raise_}% + all-in, "
      f"accuracy {a.accuracy:g}, iso {a.iso}, dump -> {a.dump}")
