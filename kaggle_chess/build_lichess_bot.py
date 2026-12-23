"""The Lichess bot in a Kaggle CPU session: the 1B hybrid, online for up to 11 hours.

    python kaggle_chess/build_lichess_bot.py                # the bot, with its search
    python kaggle_chess/build_lichess_bot.py --searchless   # the 1B model alone
    python kaggle_chess/build_lichess_bot.py --gpu          # 512 simulations, on a T4
    kaggle kernels push -p kaggle_chess/notebooks/lichess_bot/

The bot plays what results/37, 39, 41 and 46 chose: the 1B model's w0.3 puzzle
fine-tune at the root, the 1B model below it, and the tree search of src/mcts.py
(128 simulations with three minutes or more on the clock, 64 below, c 0.3) instead of
depth 2, seeking games against other bots (`--seek`). A CPU session, which uses no GPU
quota: on a Kaggle CPU 64 simulations take 3.8 s per move at the median and 4.8 s at
worst (results/42), depth 2 took 2.9 and 5.0 (results/40); 128 cost exactly twice 64 on
a T4 (results/46), so about 7.7 s here.

CLOCKS sets the session's speed. results/43 played rapid (10+3, 1781 to 1855); the
paper's searchless 9M model is rated 2054 in *blitz* against bots, so this session plays
blitz only: it offers 5+3, then 3+2, and declines any other speed. Replaying results/43's
own move times, 5+3 keeps 98.5% of moves at the full 64 simulations; 3+2 halves them
under 90 s for about half the moves and never reaches the bare network.

`--searchless` plays the 1B model with no search and no puzzle fine-tune, one forward
pass per legal move: the row of the paper's Table 1 this repository can fill, next to
the 9M model's 2054 in blitz against bots. Same account, clocks and opponents window as
results/44, so the blitz rating will move towards the bare model's. Fixed before the
session: the number reported is the performance rating over every rated blitz game, with
the formula of results/44, whatever it turns out to be. Two differences from the paper's
setup stay: its bot samples the first five moves at temperature 0.005 and lets Stockfish
pick among the top moves in positions already won; this one always plays its best move
and has no engine, only the rules (mate in one, draws scored as half a point).

`--gpu` is the session results/53 called for: 512 simulations beat 128 by 95 Elo (71 to
119), and a T4 makes them affordable. It plays rapid 10+3 only, like results/43, whose
1933 (1830 to 2048) with 64 simulations on the CPU is the number to read it next to. One
process on a T4 took 9 ms per network call (results/46), so 512 simulations take at most
about 4.6 s and on average, stopping once the move is settled, about 3.2 s: with 3 s back
per move the clock stays above three minutes for some 260 moves, and below that the bot
plays the smaller searches it plays on the CPU. It uses GPU quota for as long as it runs,
about 11 hours. Fixed before the session: the number reported is the performance rating
over every rated rapid game, whatever it turns out to be; the match, not this session, is
what says how much 512 is worth.

The token never touches this repository, the notebook or its log. It comes from a
Kaggle secret named LICHESS_TOKEN, which the account owner adds and attaches to this
notebook in the Kaggle editor (Add-ons -> Secrets); the notebook hands it to the bot
only through the environment of the bot's own process, the one place src/lichess_bot.py
reads it from. Without the secret the notebook says so and ends.

Stopping: Kaggle kills a session at 12 hours, and a bot killed mid-game loses that game
on time. At STOP_H the notebook sends the bot SIGTERM, which stops new games and lets
the one on the board finish; if it is still on at LEAVE_H, a second SIGTERM leaves at
once.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_long_run import ROOT, SOURCES, _notebook  # noqa: E402
from build_search_both_range import repo_setup_cell  # noqa: E402

ONE_B_KERNEL = "nicolangileri/gpt-from-scratch-chess-1b-s5"             # chess_1B.pt
W1B_KERNEL = "nicolangileri/gpt-from-scratch-chess-1b-w03-match"        # chess_1B_w03.pt
DIR = "kaggle_chess/notebooks/lichess_bot"
KERNEL_ID = "nicolangileri/gpt-from-scratch-chess-lichess-bot"
BOT_SOURCES = SOURCES + ["src/lichess_bot.py"]
SECRET = "LICHESS_TOKEN"
CLOCKS = "5+3,3+2"            # blitz only; None: rapid first, as in results/38 and 43
GPU_CLOCKS = "10+3"           # --gpu: rapid only, next to results/43
GPU_SIMS = 512                # results/53
STOP_H = 11.0                 # no new games after this
LEAVE_H = 11.75               # leave even mid-game: Kaggle kills at 12h


def models_cell() -> str:
    return f'''\
import glob

def one(pattern):
    hits = glob.glob(pattern, recursive=True)
    assert len(hits) == 1, f"{{pattern}}: {{hits}}"
    return hits[0]
ROOT_CKPT = one("/kaggle/input/**/{W1B_KERNEL.split("/")[1]}/**/chess_1B_w03.pt")
LEAF_CKPT = one("/kaggle/input/**/{ONE_B_KERNEL.split("/")[1]}/**/chess_best.pt")
print("[session] root", ROOT_CKPT, "| leaves", LEAF_CKPT, flush=True)
'''


def secret_cell() -> str:
    """Read the token. Nothing about it is printed: not the value, not its length, not
    the error text of a failed read, which could quote it."""
    return f'''\
try:
    from kaggle_secrets import UserSecretsClient
    _TOKEN = (UserSecretsClient().get_secret("{SECRET}") or "").strip() or None
except Exception as exc:                      # not attached, or not a Kaggle session
    print(f"[session] secret read failed: {{type(exc).__name__}}", flush=True)
    _TOKEN = None
if _TOKEN is None:
    print("[session] no {SECRET} secret on this notebook: add it in the editor under "
          "Add-ons -> Secrets, attach it, and run again. Not starting the bot.", flush=True)
'''


def bot_cell(searchless: bool = False, gpu: bool = False) -> str:
    offered = GPU_CLOCKS if gpu else CLOCKS
    clocks = f', "--clocks", "{offered}"' if offered else ""
    sims, device = (GPU_SIMS, "cuda") if gpu else (128, "cpu")
    player = ('"--ckpt", LEAF_CKPT, "--depth", "1"' if searchless else
              '"--ckpt", ROOT_CKPT, "--leaf_ckpt", LEAF_CKPT,\n         '
              f'"--sims", "{sims}", "--c_puct", "0.3"')
    return f'''\
import os, signal, subprocess, sys, threading, time

def run_bot():
    env = {{**os.environ, "{SECRET}": _TOKEN, "PYTHONUNBUFFERED": "1"}}
    check = subprocess.run([sys.executable, "-m", "src.lichess_bot", "--check"],
                           env=env, capture_output=True, text=True)
    print(check.stdout + check.stderr, flush=True)
    if check.returncode:
        print("[session] the token check failed: not starting the bot", flush=True)
        return
    bot = subprocess.Popen(
        [sys.executable, "-m", "src.lichess_bot", {player},
         "--device", "{device}", "--seek"{clocks}],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    def stream():
        for line in bot.stdout:
            print(line, end="", flush=True)
    reader = threading.Thread(target=stream, daemon=True)
    reader.start()
    print(f"[session] bot started {{(time.time() - T0) / 3600:.2f}}h in", flush=True)
    for deadline, what in ((T0 + {STOP_H} * 3600, "stop: no new games, finish this one"),
                           (T0 + {LEAVE_H} * 3600, "leave now")):
        try:
            bot.wait(timeout=max(1, deadline - time.time()))
            break
        except subprocess.TimeoutExpired:
            print(f"[session] {{(time.time() - T0) / 3600:.2f}}h: {{what}}", flush=True)
            bot.send_signal(signal.SIGTERM)
    try:
        bot.wait(timeout=120)
    except subprocess.TimeoutExpired:
        bot.kill()
    reader.join(timeout=10)
    print(f"[session] bot ended at {{(time.time() - T0) / 3600:.2f}}h, code {{bot.returncode}}",
          flush=True)

if _TOKEN is not None:
    run_bot()
'''


def build(out_dir: Path, searchless: bool = False, gpu: bool = False) -> Path:
    if searchless and gpu:
        raise SystemExit("--gpu is for the search: the bare network needs no GPU")
    out_dir.mkdir(exist_ok=True)
    (out_dir / "lichess_bot_kernel.ipynb").write_text(json.dumps(_notebook(
        [repo_setup_cell(BOT_SOURCES), models_cell(), secret_cell(),
         bot_cell(searchless, gpu)]), indent=1))
    meta = json.loads((ROOT / "kaggle_chess" / "kernel-metadata.json").read_text())
    meta.update({"id": KERNEL_ID, "title": KERNEL_ID.split("/")[-1],
                 "code_file": "lichess_bot_kernel.ipynb", "enable_gpu": gpu,
                 "enable_internet": True, "dataset_sources": [],
                 "kernel_sources": [W1B_KERNEL, ONE_B_KERNEL]})
    if not gpu:
        meta.pop("machine_shape", None)
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return out_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--searchless", action="store_true", help="the 1B model alone, no search")
    ap.add_argument("--gpu", action="store_true",
                    help=f"{GPU_SIMS} simulations on a T4, rapid only; uses GPU quota")
    a = ap.parse_args()
    build(ROOT / DIR, a.searchless, a.gpu)
    print(f"wrote {DIR}/")
