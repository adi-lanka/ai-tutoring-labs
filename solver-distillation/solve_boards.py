"""Solve a list of boards unattended (overnight), one after another or several at once.

  caffeinate -i python3 solve_boards.py --solver ~/TexasSolver/install/console_solver --boards boards_flop_long.txt --out rows
  python3 solve_boards.py --solver ... --boards boards_flop_long.txt --out rows --parallel 12 --threads 8    # a 96-core cloud box

caffeinate -i keeps a Mac awake; without it the loop stops when the Mac sleeps. On a server use nohup.
For each board: write the config (make_config.py, the SAME settings for every board so the action lines match across
boards), run the solver, parse the dump to rows/<board>.csv.gz, delete the dump (keep with --keep_dumps), and add a
line to rows/solve_log.csv (seconds, final exploitability, dump MB, rows, warnings).
Boards whose rows file already exists are skipped, so you can stop it (Ctrl-C) and start it again.
A board that crashes or runs past --timeout minutes is logged as failed and the loop moves on.
--parallel N runs N solver processes at once; the solver is CPU-bound, so N x --threads should be about the core count
(--threads 0 = cores // N), and each flop solve needs ~1.6 GB of RAM. On a laptop N > 1 gains nothing.
Thousands of boards: add --sample 50000 to keep 50k random rows per board (the trainer can't use more anyway).
The log also records the solver's final exploitability (% of pot) per board: the achieved accuracy, not the requested one.
Extra flags after -- go to make_config.py, e.g.  -- --pot 100 --bet 66
"""
import argparse, csv, os, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--solver", required=True, help="path to console_solver (inside the solver's install folder)")
ap.add_argument("--boards", default=os.path.join(HERE, "boards.txt")); ap.add_argument("--out", default="rows")
ap.add_argument("--timeout", type=float, default=30, help="minutes per board before giving up on it")
ap.add_argument("--threads", type=int, default=8, help="solver threads per board (0 = cores // parallel)")
ap.add_argument("--parallel", type=int, default=1, help="boards solved at the same time")
ap.add_argument("--accuracy", type=float, default=0.5)
ap.add_argument("--keep_dumps", action="store_true")
ap.add_argument("--sample", type=int, default=0, help="keep only this many random rows per board (0 = all); 50000 makes 1,000 boards ~1 GB")
a, extra = ap.parse_known_args()
extra = [x for x in extra if x != "--"]

solver = os.path.abspath(os.path.expanduser(a.solver)); install = os.path.dirname(solver)
if not os.path.exists(solver): sys.exit(f"no solver at {solver}")
out = os.path.abspath(a.out); os.makedirs(out, exist_ok=True)
boards = [l.split("#")[0].strip() for l in open(a.boards)]; boards = [b for b in boards if b]
threads = a.threads or max(1, (os.cpu_count() or 8) // a.parallel)
log_path = os.path.join(out, "solve_log.csv"); new_log = not os.path.exists(log_path)
lock = threading.Lock()
print(f"{len(boards)} boards -> {out}   (solver {solver}, {a.parallel} at a time x {threads} threads, accuracy {a.accuracy})")


def fname(b): return b.replace(",", "").replace(" ", "")


def do_board(b):
    """Solve + parse one board. Returns (status, secs, expl, mb, nrows, warn)."""
    name = fname(b); rows = os.path.join(out, name + ".csv.gz")
    cfg, dump = os.path.join(out, name + ".txt"), os.path.join(out, name + ".json")
    subprocess.run([sys.executable, os.path.join(HERE, "make_config.py"), "--board", b, "--out", cfg, "--dump", dump,
                    "--threads", str(threads), "--accuracy", str(a.accuracy)] + extra, check=True, stdout=subprocess.DEVNULL)
    t0 = time.time(); status = "ok"; slog = os.path.join(out, name + ".solver.log")
    with open(slog, "w") as lf:
        try:
            r = subprocess.run([solver, "-i", cfg], cwd=install, stdout=lf, stderr=subprocess.STDOUT, timeout=a.timeout * 60)
            if r.returncode != 0: status = f"solver exit {r.returncode}"
        except subprocess.TimeoutExpired:
            status = "timeout"
    secs = time.time() - t0
    expl = ""
    try:   # the solver prints "Total exploitability X precent" every print_interval iterations; keep the last one
        lines = [l for l in open(slog, errors="replace") if "exploitability" in l and "Total" in l]
        if lines: expl = lines[-1].split("exploitability")[1].split()[0]
    except OSError:
        pass
    if status == "ok" and not os.path.exists(dump): status = "no dump written"
    mb = os.path.getsize(dump) / 1e6 if os.path.exists(dump) else 0
    nrows, warn = "", ""
    if status == "ok":
        tmp = os.path.join(out, name + ".tmp.csv.gz")
        p = subprocess.run([sys.executable, os.path.join(HERE, "parse_dump.py"), dump, tmp, "--board", b, "--config", cfg]
                           + (["--sample", str(a.sample)] if a.sample else []), capture_output=True, text=True)
        if p.returncode != 0:
            status = "parse failed"; open(os.path.join(out, name + ".parse.log"), "w").write(p.stdout + p.stderr)
        else:
            os.replace(tmp, rows)
            for line in p.stdout.splitlines():
                if "rows," in line: nrows = line.split(" rows")[0]
                if line.startswith("sampled "): nrows = line.split()[1]
                if line.startswith("WARNING"): warn += line + " "
            if not a.keep_dumps: os.remove(dump)
    return status, secs, expl, mb, nrows, warn.strip()


todo = [b for b in boards if not os.path.exists(os.path.join(out, fname(b) + ".csv.gz"))]
print(f"{len(boards) - len(todo)} already done, {len(todo)} to go", flush=True)
done_times, finished = [], 0
with open(log_path, "a", newline="") as logf, ThreadPoolExecutor(max_workers=a.parallel) as pool:
    w = csv.writer(logf)
    if new_log: w.writerow(["time", "board", "status", "solve_seconds", "final_exploitability_pct", "dump_mb", "rows", "warnings"]); logf.flush()
    futures = {pool.submit(do_board, b): b for b in todo}
    try:
        for fut in as_completed(futures):
            b = futures[fut]
            try:
                status, secs, expl, mb, nrows, warn = fut.result()
            except Exception as e:   # a bug in this script or make_config, not the solver
                status, secs, expl, mb, nrows, warn = f"error: {e}", 0, "", 0, "", ""
            finished += 1
            w.writerow([time.strftime("%Y-%m-%d %H:%M"), b, status, round(secs), expl, round(mb, 1), nrows, warn]); logf.flush()
            if status == "ok": done_times.append(secs)
            left = len(todo) - finished
            eta = f", about {left * (sum(done_times) / len(done_times)) / a.parallel / 60:.0f} min left" if done_times and left else ""
            print(f"[{finished}/{len(todo)}] {b}: {status} in {secs / 60:.1f} min, exploitability {expl or '?'}%, dump {mb:.0f} MB, "
                  f"{nrows or 0} rows{('  ' + warn) if warn else ''}{eta}", flush=True)
    except KeyboardInterrupt:
        print("\nstopping: no new boards will start; running solver processes keep going until done or killed "
              "(pkill console_solver). Run the same command again to resume.", flush=True)
        pool.shutdown(wait=False, cancel_futures=True); raise SystemExit(130)
print(f"finished. log: {log_path}")
