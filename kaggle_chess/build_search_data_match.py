"""One GPU session: does the puzzle exchange rate of results/47 hold over the board?

    python kaggle_chess/build_search_data_match.py --quota_h 11.4
    kaggle kernels push -p kaggle_chess/notebooks/search_data_match/

results/47 put the tree search at 0 to 256 simulations on the base models after 100M,
225M, 500M and 1B training examples, on puzzles. The curves ran parallel, and two pairs
from them are tested here in games, each fixed before this session from the curves alone:

1. **500M at 8 simulations against 1B with no search.** On puzzles the 500M model
   reaches the 1B model's bare accuracy at about 8 simulations (66.80% against 66.85%):
   a doubling of data bought with search, where the doubling was worth about 4 points.
2. **100M at 256 simulations against 225M with no search.** On puzzles 256 simulations
   do not buy that doubling (56.2% against 59.0%, 2.8 points short, 0.9 to 4.8): a
   doubling worth 10.9 points.

Side A is always the model with search; B is the larger model's bare network (src/mcts.py
at 0 simulations, the "none" column of results/47). The same network at the root and at
the leaves, c 0.3 and prior temperature 0.05, as in results/47. The 800 positions of
results/33-46 (seed 0), each played twice with colours swapped.

Pair 1 is cheap (about 0.07 s per move for A, 0.01 for B on a T4), so card 0 plays all
800 positions of it and then joins pair 2. Pair 2 costs about 1.7 s per move for A, so
the deadline cuts it: card 1 plays its even positions, card 0 its odd ones once pair 1 is
done, each stopping cleanly between positions.

Decided before the games, for each pair, from A's Elo and its 95% interval clustered by
position (the two games of each position):
- the interval contains zero: the puzzle exchange rate holds over the board for pair 1;
  for pair 2 the games cannot tell the two sides apart, which the puzzles did;
- it excludes zero in A's favour: search is worth more in games than on puzzles;
- it excludes zero against A: search is worth less in games than on puzzles for pair 1;
  for pair 2 the games agree with the puzzles that search did not buy the doubling.
No prediction is made about the size of either effect.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_long_run import ROOT, _notebook  # noqa: E402
from build_mcts_match import (ONE_B_KERNEL, POSITIONS, W1B_KERNEL,  # noqa: E402
                              setup_cell, start_cell)
from build_search_curve import BASE_KERNEL, CHECKPOINTS_DATASET  # noqa: E402

DIR = "kaggle_chess/notebooks/search_data_match"
KERNEL_ID = "nicolangileri/gpt-from-scratch-chess-search-data-match"
PAIRS = {"p1": ("500M", 8, "1B"), "p2": ("100M", 256, "225M")}   # A, A's sims, B (bare)
C_PUCT, TAU = 0.3, 0.05
END_BEFORE_QUOTA_H = 0.08
MATCH_EARLY_H = 0.10                     # a match's deadline, before the session's


def match_cell() -> str:
    return f'''\
CKPT = {{"1B": ONE_B,
        "500M": one("/kaggle/input/**/{BASE_KERNEL.split("/")[1]}/**/chess_best.pt"),
        "225M": one("/kaggle/input/**/{CHECKPOINTS_DATASET.split("/")[1]}/**/chess_225M.pt"),
        "100M": one("/kaggle/input/**/{CHECKPOINTS_DATASET.split("/")[1]}/**/chess_100M.pt")}}
print("[session] checkpoints", CKPT, flush=True)
PAIRS = {json.dumps(PAIRS)}

def match_job(pair, part, slice_):
    a, sims, b = PAIRS[pair]
    out = f"match_{{pair}}_{{a}}_sims{{sims}}_vs_{{b}}_part{{part}}.json"
    return ["src.match", "--a", CKPT[a], "--a_sims", str(sims),
            "--b", CKPT[b], "--b_sims", "0",
            "--c_puct", "{C_PUCT}", "--tau", "{TAU}",
            "--positions", "{POSITIONS}", "--slice", slice_,
            "--bag", DATA + "/test.bag", "--device", "cuda", "--threads", "2",
            "--seed", "0", "--hours", f"{{max(0.01, hours_left() - {MATCH_EARLY_H}):.3f}}",
            "--out", out], out

QUEUES = [[("p1", 0, "0/1"), ("p2", 1, "1/2")],      # card 0: all of pair 1, then pair 2
          [("p2", 0, "0/2")]]                         # card 1: pair 2

def run_queue(card, jobs, codes):
    for pair, part, slice_ in jobs:
        if hours_left() < {MATCH_EARLY_H} + 0.05:
            codes[f"{{pair}}_part{{part}}"] = "not started: deadline"
            continue
        args, out = match_job(pair, part, slice_)
        codes[out] = finish(*launch(args, card, out[:-5]))

print(f"[session] matches from {{(time.time() - T0) / 3600:.2f}}h", flush=True)
codes = {{}}
threads = [threading.Thread(target=run_queue, args=(card, q, codes)) for card, q in enumerate(QUEUES)]
for t in threads: t.start()
for t in threads: t.join()
print(f"[session] done at {{(time.time() - T0) / 3600:.2f}}h: {{codes}}", flush=True)
'''


def build(quota_h: float, out_dir: Path) -> Path:
    end_h = round(quota_h - END_BEFORE_QUOTA_H, 2)
    if not 4 <= end_h <= 11.5:
        raise SystemExit(f"--quota_h {quota_h}: jobs would end at {end_h}h")
    out_dir.mkdir(exist_ok=True)
    (out_dir / "search_data_match_kernel.ipynb").write_text(json.dumps(_notebook(
        [setup_cell(), start_cell(end_h), match_cell()]), indent=1))
    meta = json.loads((ROOT / "kaggle_chess" / "kernel-metadata.json").read_text())
    meta.update({"id": KERNEL_ID, "title": KERNEL_ID.split("/")[-1],
                 "code_file": "search_data_match_kernel.ipynb",
                 "dataset_sources": [CHECKPOINTS_DATASET],
                 "kernel_sources": [W1B_KERNEL, ONE_B_KERNEL, BASE_KERNEL]})
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quota_h", type=float, required=True,
                    help="GPU hours this session may use; check `kaggle quota` and keep a margin")
    a = ap.parse_args()
    build(a.quota_h, ROOT / DIR)
    print(f"wrote {DIR}/: jobs end {a.quota_h - END_BEFORE_QUOTA_H:.2f}h after the "
          "session starts")


if __name__ == "__main__":
    main()
