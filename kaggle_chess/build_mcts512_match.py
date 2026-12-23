"""One GPU session: the bot's tree search at 512 simulations against itself at 128.

    python kaggle_chess/build_mcts512_match.py --quota_h 11.5
    kaggle kernels push -p kaggle_chess/notebooks/mcts512_vs_128/

The bot plays on a Kaggle CPU, where 128 simulations take several seconds a move. On a T4
they take 1.13 s (results/46), so a GPU session of the bot could run 512 in about the time
the CPU needs for 128. The account has 30 GPU hours a week that nothing else is using.
Doubling the simulations was worth +56 Elo from 32 to 64 (results/41) and +35 from 64 to
128 (results/46). Are two more doublings worth moving the bot to the GPU?

Both sides are the bot: the 1B model's w0.3 fine-tune at the root, the 1B model below, c
0.3 and prior temperature 0.05. The 800 positions of results/33-50 (seed 0), each played
twice with colours swapped.

Two changes against results/46 give more games in the same hours; neither changes a move:
- `MCTS.best_move` stops once the most visited move cannot be caught
  (tests/test_mcts.py checks it against the full search);
- two processes per card, four in all, each on its own share of the positions. One
  process leaves the card idle while Python prepares the next node. The seconds per move
  of this match are therefore not those of a bot alone on a card.
The deadline stops every process cleanly between positions, so the match covers part of
the list, an even sample of it.

Decided before the games: a GPU session of the bot at 512 simulations is built only if the
95% interval of the Elo, clustering the two games of each position, excludes zero in 512's
favour. If it contains zero the bot stays where it is. No prediction is made on the size.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_long_run import ROOT, _notebook  # noqa: E402
from build_mcts_match import (ONE_B_KERNEL, POSITIONS, TAU, W1B_KERNEL,  # noqa: E402
                              start_cell)
from build_search_both_range import repo_setup_cell  # noqa: E402

DIR = "kaggle_chess/notebooks/mcts512_vs_128"
KERNEL_ID = "nicolangileri/gpt-from-scratch-chess-mcts512-vs-128"
SIMS_A, SIMS_B = 512, 128
C_PUCT = 0.3
JOBS = 4                                 # two per card
END_BEFORE_QUOTA_H = 0.08
MATCH_EARLY_H = 0.15                     # a position is two games of up to 300 plies


def match_cell() -> str:
    return f'''\
hours = hours_left() - {MATCH_EARLY_H}
print(f"[session] {{os.cpu_count()}} CPUs, match from {{(time.time() - T0) / 3600:.2f}}h, "
      f"{{hours:.2f}}h per job", flush=True)
jobs = []
for part in range({JOBS}):
    out = f"match_mcts{SIMS_A}_vs_mcts{SIMS_B}_part{{part}}.json"
    args = ["src.match", "--a", W1B, "--a_leaf", ONE_B, "--a_sims", "{SIMS_A}",
            "--b", W1B, "--b_leaf", ONE_B, "--b_sims", "{SIMS_B}",
            "--c_puct", "{C_PUCT}", "--tau", "{TAU}",
            "--positions", "{POSITIONS}", "--slice", f"{{part}}/{JOBS}",
            "--bag", DATA + "/test.bag", "--device", "cuda", "--threads", "1",
            "--seed", "0", "--hours", str(hours), "--out", out]
    jobs.append(launch(args, part % 2, out.split(".")[0]))
codes = [finish(*p) for p in jobs]
print(f"[session] done at {{(time.time() - T0) / 3600:.2f}}h: {{codes}}", flush=True)
'''


def build(quota_h: float, out_dir: Path) -> Path:
    end_h = round(quota_h - END_BEFORE_QUOTA_H, 2)
    if not 4 <= end_h <= 11.5:
        raise SystemExit(f"--quota_h {quota_h}: jobs would end at {end_h}h")
    out_dir.mkdir(exist_ok=True)
    (out_dir / "mcts512_match_kernel.ipynb").write_text(json.dumps(_notebook(
        [repo_setup_cell(), start_cell(end_h), match_cell()]), indent=1))
    meta = json.loads((ROOT / "kaggle_chess" / "kernel-metadata.json").read_text())
    meta.update({"id": KERNEL_ID, "title": KERNEL_ID.split("/")[-1],
                 "code_file": "mcts512_match_kernel.ipynb", "dataset_sources": [],
                 "kernel_sources": [W1B_KERNEL, ONE_B_KERNEL]})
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
