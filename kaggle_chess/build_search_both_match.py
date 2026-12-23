"""One GPU session: with search on both sides, how many simulations is a doubling of data worth?

    python kaggle_chess/build_search_both_match.py --quota_h 11.4
    kaggle kernels push -p kaggle_chess/notebooks/search_both_match/

results/48 played the smaller model with search against the larger one's bare network,
and search won by far more than the puzzles of results/47 predicted. The bot always
searches, so the question that matters for it is the exchange rate when both sides do.
Two matches, each fixed before this session, against the model after 1B training
examples at 8 simulations:

1. **500M at 16 simulations against 1B at 8**: twice the simulations for half the data.
2. **500M at 32 simulations against 1B at 8**: four times the simulations.

Side A is always the 500M model, B the 1B one. The base models only (no puzzle
fine-tune), the same network at the root and at the leaves, c 0.3 and prior temperature
0.05 on both sides, as in results/47 and 48. The 800 positions of results/33-48 (seed 0),
each played twice with colours swapped. One match per card: from results/47-48, about
5 hours for the first and 8 for the second on a T4; the deadline stops a match cleanly
between positions if it runs longer.

Decided before the games, for each match, from A's Elo and its 95% interval clustered by
position (the two games of each position):
- the interval contains zero: at that ratio of simulations, search buys the doubling of
  data with search on both sides;
- it excludes zero against A: that many simulations do not buy the doubling;
- it excludes zero in A's favour: they buy more than the doubling.
Read together, the exchange rate is the smallest of the two ratios whose interval is
not against A; if both are against A, it is above four times the simulations.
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
from build_search_curve import BASE_KERNEL  # noqa: E402

DIR = "kaggle_chess/notebooks/search_both_match"
KERNEL_ID = "nicolangileri/gpt-from-scratch-chess-search-both-match"
PAIRS = {"q1": ("500M", 16, "1B", 8), "q2": ("500M", 32, "1B", 8)}   # A, sims, B, sims
C_PUCT, TAU = 0.3, 0.05
END_BEFORE_QUOTA_H = 0.08
MATCH_EARLY_H = 0.10                     # a match's deadline, before the session's


def match_cell() -> str:
    return f'''\
CKPT = {{"1B": ONE_B,
        "500M": one("/kaggle/input/**/{BASE_KERNEL.split("/")[1]}/**/chess_best.pt")}}
print("[session] checkpoints", CKPT, flush=True)
PAIRS = {json.dumps(PAIRS)}

def match_job(pair, part, slice_):
    a, a_sims, b, b_sims = PAIRS[pair]
    out = f"match_{{pair}}_{{a}}_sims{{a_sims}}_vs_{{b}}_sims{{b_sims}}_part{{part}}.json"
    return ["src.match", "--a", CKPT[a], "--a_sims", str(a_sims),
            "--b", CKPT[b], "--b_sims", str(b_sims),
            "--c_puct", "{C_PUCT}", "--tau", "{TAU}",
            "--positions", "{POSITIONS}", "--slice", slice_,
            "--bag", DATA + "/test.bag", "--device", "cuda", "--threads", "2",
            "--seed", "0", "--hours", f"{{max(0.01, hours_left() - {MATCH_EARLY_H}):.3f}}",
            "--out", out], out

QUEUES = [[("q1", 0, "0/1")],                         # card 0: 16 against 8
          [("q2", 0, "0/1")]]                         # card 1: 32 against 8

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
    (out_dir / "search_both_match_kernel.ipynb").write_text(json.dumps(_notebook(
        [setup_cell(), start_cell(end_h), match_cell()]), indent=1))
    meta = json.loads((ROOT / "kaggle_chess" / "kernel-metadata.json").read_text())
    meta.update({"id": KERNEL_ID, "title": KERNEL_ID.split("/")[-1],
                 "code_file": "search_both_match_kernel.ipynb",
                 "dataset_sources": [],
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
