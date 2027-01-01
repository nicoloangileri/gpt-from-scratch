"""Points 2 to 4 of build_seeds.py, measured in one session on two T4s.

    python kaggle_chess/build_seeds_eval.py --quota_h 7.3
    kaggle kernels push -p kaggle_chess/notebooks/seeds_eval/

The rule is in build_seeds.py. This file fixes the sizes, before any of the new models
exists. Two cards take the jobs below from one list, in this order, until the deadline:

- puzzles: the first 2,000 at 0, 8 and 64 simulations for the four new models, c = 0.3 and
  temperature 0.05 as in results/47, which has the same rows for the first runs (about 0.9
  hours on two cards);
- games without search between the three 225M models, the 800 positions of results/33-50
  for each pair (about 1.2 hours);
- games with search on both sides, 100M at 16 simulations against 225M at 8, one match per
  seed. All 800 positions would take about 6.4 hours of one card per match, so each match
  is cut in eight slices of 100 positions and the three seeds take turns: when the time is
  over, every seed has played the same slices, or one more. What is read is every position
  played, however many they are; nothing looks at a result before stopping.

The first runs are the checkpoints of results/47-50; the new ones come from the output of
the training sessions, where the 10,000 puzzles without search (point 1) are measured too.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_500m import BASE, CHECKPOINTS_DATASET, USER, _meta, _write  # noqa: E402
from build_mcts_match import POSITIONS, TEST_BAG, TUNE_PUZZLES  # noqa: E402
from build_search_both_range import repo_setup_cell  # noqa: E402
from build_seeds import SEEDS, session_id  # noqa: E402

KERNEL_ID = f"{USER}/gpt-from-scratch-chess-seeds-eval"
FIRST = 1337                              # the seed of the first runs
C_PUCT, TAU = 0.3, 0.05
SIMS = (0, 8, 64)
A_SIMS, B_SIMS, SLICES = 16, 8, 8
END_BEFORE_QUOTA_H = 0.08
JOB_MARGIN_H = 0.05                       # a job's own deadline, before the session's


def jobs() -> list[list[str]]:
    """[kind, ...] in the order the cards take them."""
    out = [["puzzles", size, seed, sims] for sims in sorted(SIMS, reverse=True)
           for size in ("100M", "225M") for seed in SEEDS]
    runs = (FIRST, *SEEDS)
    pairs = [(a, b) for i, a in enumerate(runs) for b in runs[i + 1:]]
    out += [["bare", a, b, part] for part in range(2) for a, b in pairs]
    out += [["search", seed, part] for part in range(SLICES) for seed in runs]
    return out


def jobs_cell(end_h: float) -> str:
    return f'''\
import glob, json, os, subprocess, sys, threading, time, urllib.request
END = T0 + {end_h} * 3600
hours_left = lambda: (END - time.time()) / 3600
DATA = "/tmp/data"
os.makedirs(DATA, exist_ok=True)
urllib.request.urlretrieve("{TEST_BAG}", DATA + "/test.bag")
assert os.path.getsize(DATA + "/test.bag") == 148_297_469, "not the test shard"
urllib.request.urlretrieve("{BASE}puzzles.csv", DATA + "/puzzles.csv")

def one(name):
    found = glob.glob("/kaggle/input/**/" + name, recursive=True)
    assert len(found) == 1, f"{{name}}: {{found}}"
    return found[0]
CKPT = {{(size, seed): one(f"chess_{{size}}.pt" if seed == {FIRST} else f"chess_{{size}}_seed{{seed}}.pt")
        for size in ("100M", "225M") for seed in {[FIRST, *SEEDS]}}}
print("[session] checkpoints", CKPT, flush=True)
JOBS = {json.dumps(jobs())}

def command(job):
    """-> (arguments, output file)"""
    kind, *rest = job
    common = ["--c_puct", "{C_PUCT}", "--tau", "{TAU}", "--device", "cuda",
              "--hours", f"{{max(0.01, hours_left() - {JOB_MARGIN_H}):.3f}}"]
    if kind == "puzzles":
        size, seed, sims = rest
        out = f"curve_{{size}}_seed{{seed}}_sims{{sims}}.json"
        return ["src.mcts", "--ckpt", CKPT[size, seed], "--sims", str(sims), "--puzzles",
                DATA + "/puzzles.csv", "--num", "{TUNE_PUZZLES}", *common, "--out", out], out
    game = ["--positions", "{POSITIONS}", "--bag", DATA + "/test.bag", "--threads", "2",
            "--seed", "0", *common]
    if kind == "bare":
        a, b, part = rest
        out = f"match_225M_seed{{a}}_vs_seed{{b}}_part{{part}}.json"
        return ["src.match", "--a", CKPT["225M", a], "--b", CKPT["225M", b], "--depth", "1",
                "--slice", f"{{part}}/2", *game, "--out", out], out
    seed, part = rest
    out = f"match_seed{{seed}}_100M_sims{A_SIMS}_vs_225M_sims{B_SIMS}_part{{part}}.json"
    return ["src.match", "--a", CKPT["100M", seed], "--a_sims", "{A_SIMS}",
            "--b", CKPT["225M", seed], "--b_sims", "{B_SIMS}",
            "--slice", f"{{part}}/{SLICES}", *game, "--out", out], out
'''


RUN = '''\
def stream(name, proc):
    for line in proc.stdout:
        print(f"[{name}] {line}", end="", flush=True)

def launch(args, card, name):
    """One job on one card; returns its exit code."""
    proc = subprocess.Popen([sys.executable, "-m", *args], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": str(card),
                                 "PYTHONUNBUFFERED": "1"})
    reader = threading.Thread(target=stream, args=(name, proc), daemon=True)
    reader.start()
    try:
        code = proc.wait(timeout=max(1, END + 180 - time.time()))
    except subprocess.TimeoutExpired:
        proc.kill()
        code = "killed at the hard stop"
    reader.join(timeout=10)
    return code

todo, lock, codes = list(JOBS), threading.Lock(), {}
def work(card):
    while True:
        with lock:
            if not todo or hours_left() < JOB_MARGIN_H + 0.02:
                return
            job = todo.pop(0)
        args, out = command(job)
        codes[out] = launch(args, card, out[:-5])
        print(f"[session] {out}: {codes[out]} at {(time.time() - T0) / 3600:.2f}h", flush=True)

threads = [threading.Thread(target=work, args=(card,)) for card in (0, 1)]
for t in threads: t.start()
for t in threads: t.join()
print(f"[session] done at {(time.time() - T0) / 3600:.2f}h, not started: {len(todo)}", flush=True)
json.dump({"codes": codes, "not_started": todo}, open("session.json", "w"), indent=1)
'''


def build(quota_h: float, sessions: dict[int, int]) -> Path:
    """`sessions`: {seed: the number of its last training session}."""
    end_h = round(quota_h - END_BEFORE_QUOTA_H, 2)
    if not 3 <= end_h <= 11.5:
        raise SystemExit(f"--quota_h {quota_h}: jobs would end at {end_h}h; the puzzles and the "
                         "games without search alone need about 2.2")
    return _write("kaggle_chess/notebooks/seeds_eval", "seeds_eval_kernel.ipynb",
                  [repo_setup_cell(), jobs_cell(end_h), f"JOB_MARGIN_H = {JOB_MARGIN_H}\n" + RUN],
                  _meta(KERNEL_ID, "seeds_eval_kernel.ipynb", gpu=True,
                        datasets=[CHECKPOINTS_DATASET],
                        kernels=[session_id(s, k) for s, k in sessions.items()]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quota_h", type=float, required=True,
                    help="GPU hours this session may use; check `kaggle quota` and keep a margin")
    ap.add_argument("--last", type=int, nargs=len(SEEDS), default=[2] * len(SEEDS),
                    help="last training session of each seed")
    a = ap.parse_args()
    print("wrote", build(a.quota_h, dict(zip(SEEDS, a.last))))


if __name__ == "__main__":
    main()
