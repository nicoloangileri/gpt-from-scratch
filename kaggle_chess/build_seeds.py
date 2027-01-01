"""Do the gaps of the curve survive another training run? The 100M and 225M models, twice more.

    python kaggle_chess/build_seeds.py pack                     # CPU: shards 0-9, once
    python kaggle_chess/build_seeds.py session 1 1              # seed 1, first session
    python kaggle_chess/build_seeds.py session 1 2 --hours 7.7  # seed 1, the rest
    kaggle kernels push -p kaggle_chess/notebooks/seeds_1_1/

Every amount of data in the README is one training run. The only run repeated so far (50M
examples, results/51) moved by 5.3 points on the puzzles, more than the 4.5 points between
225M and 500M examples and the 3.2 between 500M and 1B. How much the larger models move
has not been measured. Here the 100M and the 225M model are trained again from scratch
with two new seeds (the first runs used 1337) and the recipe of the first runs:

- 100M: 97,656 steps of 1,024 from random weights, lr 1e-3 to 1e-4, shards 0-5;
- 225M: 122,070 more steps from the best checkpoint of that run, lr 5e-4 to 5e-5, shards 0-9.

The model is the checkpoint with the lowest validation loss, as it was then. A new seed
changes the initial weights and the order of the batches, not the data. Two things differ
from the first runs, as they did for the 500M and 1B ones: two T4s share each batch
instead of one doing all of it, and the Kaggle image is newer.

Decided before the first session, with three runs at each size:

1. Puzzles without search, all 10,000: mean and standard deviation of the three runs at
   100M and at 225M, and the pooled deviation s (4 degrees of freedom). Two single runs
   are told apart when they differ by more than 2.78 x s x sqrt(2), the 95% limit of a t
   with 4 degrees of freedom. The gaps of the curve are read against that limit: 11.2
   points from 100M to 225M, 4.5 to 500M, 3.2 to 1B. For the last two it assumes that the
   larger models move as much as these, which stays unmeasured.
2. Search on puzzles, the first 2,000 at 0, 8 and 64 simulations, same settings as
   results/47. "Search adds the same whatever the data" stands if the 95% interval of the
   difference between the mean gains from 0 to 64 (three runs at 100M, three at 225M)
   contains zero and the difference is under 2 points. "Search does not close the gap"
   stands if, for each of the three seeds, the 100M model at 64 simulations solves fewer
   puzzles than the 225M model without search.
3. Games with search on both sides, the 100M model at 16 simulations against the 225M
   model of the same seed at 8, one match per seed on the positions of results/33-50.
   "A doubling of data is worth more than a doubling of search" stands at this size if all
   three 95% intervals exclude zero against the 100M model.
4. Games between the three 225M models, without search: how many Elo a rerun moves, to be
   read next to the -4 and -24 Elo of results/49 and 50. Reported, no rule.

Three runs give a rough deviation: with 4 degrees of freedom the true one can be from 0.6
to 2.9 times the one measured. Whatever fails is reported as failed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_500m import BASE, USER, _meta, _write, gpu_cell, run_cell  # noqa: E402
from build_long_run import SESSION_HOURS  # noqa: E402
from build_search_both_range import repo_setup_cell  # noqa: E402

SEEDS = (1, 2)
BATCH = 1024
VAL_RECORDS = 200_000                     # the first records of shard 0, as in every run
STAGES = [
    {"name": "100M", "shards": list(range(6)), "records": 75_076_713,
     "max_steps": 100_000_000 // BATCH, "lr": 1e-3, "min_lr": 1e-4},
    {"name": "225M", "shards": list(range(10)), "records": 82_195_730,
     "max_steps": 125_000_000 // BATCH, "lr": 5e-4, "min_lr": 5e-5},
]
PACK_ID = f"{USER}/gpt-from-scratch-chess-seeds-pack"


def session_id(seed: int, k: int) -> str:
    return f"{USER}/gpt-from-scratch-chess-seed{seed}-s{k}"


# --- the packing kernel (CPU) -------------------------------------------------------

PACK = '''\
import glob, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

OUT = "/kaggle/working/packed"            # mounted by the GPU sessions
TMP = "/kaggle/temp" if os.path.isdir("/kaggle/temp") else "/tmp"
ONE = """
import os, sys, urllib.request
from src.chess_data import prepare_chessbench
i, out, tmp, base, val = int(sys.argv[1]), *sys.argv[2:5], int(sys.argv[5])
bag = f"{tmp}/shard_{i}.bag"
urllib.request.urlretrieve(f"{base}train/action_value-{i:05d}-of-02148_data.bag", bag)
prepare_chessbench([bag], f"{out}/shard_{i:05d}", report_every=10**12, val_records=val if i == 0 else 0)
os.remove(bag)
"""

def pack(i):
    subprocess.run([sys.executable, "-c", ONE, str(i), OUT, TMP, BASE, str(VAL_RECORDS)], check=True)
    print(f"[pack] shard {i} at {time.time() - T0:.0f}s", flush=True)

os.makedirs(OUT, exist_ok=True)
with ThreadPoolExecutor(os.cpu_count()) as pool:
    list(pool.map(pack, STAGES[-1]["shards"]))
size = lambda i, split: os.path.getsize(f"{OUT}/shard_{i:05d}/{split}_buckets.bin")
for stage in STAGES:
    n = sum(size(i, "train") for i in stage["shards"])
    assert n == stage["records"], (stage["name"], n)
assert size(0, "val") == VAL_RECORDS
json.dump({"shards": STAGES[-1]["shards"], "train_records": STAGES[-1]["records"],
           "val_records": VAL_RECORDS}, open(OUT + "/manifest.json", "w"))
print(f"[pack] done in {time.time() - T0:.0f}s", flush=True)
'''


def build_pack() -> Path:
    head = f'BASE, VAL_RECORDS = "{BASE}", {VAL_RECORDS}\nSTAGES = {json.dumps(STAGES)}\n'
    return _write("kaggle_chess/notebooks/seeds_pack", "pack_kernel.ipynb",
                  [repo_setup_cell(), head + PACK],
                  _meta(PACK_ID, "pack_kernel.ipynb", gpu=False, datasets=[], kernels=[]))


# --- the training sessions (two T4s) ------------------------------------------------

INPUTS = '''\
import glob, json, os, shutil, time, torch, urllib.request

def only(name):
    found = glob.glob("/kaggle/input/**/" + name, recursive=True)
    assert len(found) <= 1, found
    return os.path.dirname(found[0]) if found else None

PACKED, PREV = only("packed/manifest.json"), only("progress.json")
assert PACKED, "the output of the packing kernel is not attached"
assert (PREV is not None) == (SESSION > 1), f"session {SESSION}, previous output: {PREV}"
if PREV:
    assert json.load(open(PREV + "/progress.json"))["seed"] == SEED, "another seed's session"

def data_dir(stage):
    """The shards of a stage, linked file by file: the loader reads every shard it finds."""
    root = f"{TMP}/data_{stage['name']}"
    for i in stage["shards"]:
        os.makedirs(f"{root}/shard_{i:05d}", exist_ok=True)
        for f in os.listdir(f"{PACKED}/shard_{i:05d}"):
            link = f"{root}/shard_{i:05d}/{f}"
            if not os.path.exists(link):
                os.symlink(f"{PACKED}/shard_{i:05d}/{f}", link)
    n = sum(os.path.getsize(f) for f in glob.glob(root + "/*/train_buckets.bin"))
    assert n == stage["records"], (stage["name"], n)
    return root
'''

TRAIN = '''\
import subprocess, sys
hours_left = lambda: HOURS - (time.time() - T0) / 3600

def next_step(run):
    """The step a run stopped before; 0 if it never started."""
    if not os.path.exists(run + "/last.pt"):
        return 0
    return torch.load(run + "/last.pt", map_location="cpu", weights_only=False)["next_step"]

def puzzles(name, ckpt):
    """All 10,000 puzzles without search. A failure here must not cost the training."""
    try:
        urllib.request.urlretrieve(BASE + "puzzles.csv", TMP + "/puzzles.csv")
        r = subprocess.run([sys.executable, "-m", "src.puzzles_eval", "--ckpt", ckpt, "--puzzles",
                            TMP + "/puzzles.csv", "--num", "10000", "--device", "cuda",
                            "--out", f"puzzles_{name}_seed{SEED}.json"],
                           capture_output=True, text=True, timeout=1800)
        print(r.stdout[-1500:], r.stderr[-1500:] if r.returncode else "", flush=True)
    except Exception as e:
        print(f"[puzzles] {name}: {e!r}", flush=True)

progress, best = {"seed": SEED, "session": SESSION, "stages": {}}, None
for stage in STAGES:
    run, last = "run_" + stage["name"], stage["max_steps"]
    os.makedirs(run, exist_ok=True)
    if PREV and os.path.isdir(f"{PREV}/{run}"):
        for f in ("last.pt", "chess_best.pt"):      # where the previous session stopped
            if os.path.exists(f"{PREV}/{run}/{f}"):
                shutil.copy(f"{PREV}/{run}/{f}", f"{run}/{f}")
    step = next_step(run)
    if step <= last:
        if hours_left() < 0.3:
            print(f"[session] {stage['name']}: no time left to start", flush=True)
            break
        start = ["--resume", run + "/last.pt"] if step else ["--init_from", best] if best else []
        print(f"[session] seed {SEED}, {stage['name']} from step {step}, {hours_left():.2f}h left",
              flush=True)
        torchrun(["--config", "configs/chess.yaml", "--device", "cuda", "--data_dir", data_dir(stage),
                  "--out_dir", run, "--seed", str(SEED), "--max_steps", str(last),
                  "--batch_size", str(BATCH), "--compile", "true", "--lr", str(stage["lr"]),
                  "--min_lr", str(stage["min_lr"]), "--warmup_steps", str(last // 40),
                  "--max_ram_gb", str(MAX_RAM_GB), "--eval_interval", "4000", "--eval_iters", "50",
                  "--log_interval", "1000", "--save_every", "2000",
                  "--deadline_s", str(hours_left() * 3600), *start])
        step = next_step(run)
    finished = step > last
    progress["stages"][stage["name"]] = {"next_step": step, "max_steps": last, "done": finished}
    json.dump(progress, open("progress.json", "w"))
    print(f"[session] {stage['name']}: next step {step:,} of {last:,}, "
          f"{(time.time() - T0) / 3600:.2f}h in", flush=True)
    if not finished:
        break
    best = f"chess_{stage['name']}_seed{SEED}.pt"
    shutil.copy(run + "/chess_best.pt", best)
    if not (PREV and os.path.exists(f"{PREV}/{best}")):    # finished in this session
        puzzles(stage["name"], best)
'''


def build_session(seed: int, k: int, hours: float = SESSION_HOURS) -> Path:
    if seed not in SEEDS or k < 1:
        raise SystemExit(f"seed {seed}, session {k}: seeds are {SEEDS}, sessions start at 1")
    if not 0.5 <= hours <= SESSION_HOURS:
        raise SystemExit(f"--hours {hours}: between 0.5 and {SESSION_HOURS}")
    head = (f'SEED, SESSION, HOURS, BATCH = {seed}, {k}, {hours}, {BATCH}\n'
            f'BASE, TMP = "{BASE}", "/tmp"\nSTAGES = {json.dumps(STAGES)}\n')
    kernels = [PACK_ID] + ([session_id(seed, k - 1)] if k > 1 else [])
    return _write(f"kaggle_chess/notebooks/seeds_{seed}_{k}", "session_kernel.ipynb",
                  [repo_setup_cell(), head + INPUTS, gpu_cell(), run_cell(), TRAIN],
                  _meta(session_id(seed, k), "session_kernel.ipynb", gpu=True, datasets=[],
                        kernels=kernels))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("pack")
    s = sub.add_parser("session")
    s.add_argument("seed", type=int)
    s.add_argument("k", type=int)
    s.add_argument("--hours", type=float, default=SESSION_HOURS)
    a = ap.parse_args()
    print("wrote", build_pack() if a.what == "pack" else build_session(a.seed, a.k, a.hours))


if __name__ == "__main__":
    main()
