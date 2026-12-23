"""One GPU session: does the paper's loss beat ours on the same data?

    python kaggle_chess/build_loss_ab.py
    kaggle kernels push -p kaggle_chess/notebooks/loss_ab/

Every model here is trained with plain cross-entropy on a one-hot bucket: 64 bins over
the win probability, one right answer, and a guess one bin off costs as much as one ten
bins off. Ruoss et al. (2024) train with HL-Gauss instead: the target is a normal around
the win probability, 0.75 bins wide, so near misses cost less. Their ablation (Table 2,
much more data than here) gives HL-Gauss 82.0% of the puzzles against 80.6% for the
one-hot loss, with the same action accuracy (61.8 and 61.9) and Kendall's tau. So the
effect to expect is small, about a point, and it may differ this far down the data curve.

Two runs of the 15M model from scratch, one per T4, with the settings of the 50M row of
the README (batch 1024, 48,828 steps, lr 1e-3 to 1e-4, shards 0-2): `ce`, the loss used
so far, and `hlg`, HL-Gauss at 0.75 bins on the exact win probability. Same seed, so the
same initial weights and the same batches in the same order; only the loss differs. Both
are judged on their final weights: the validation loss is the one-hot one, which
HL-Gauss does not minimise, so picking a checkpoint by it would favour `ce`.

Decided before the session:
1. Puzzles: the 10,000 test puzzles, `hlg` minus `ce`, paired puzzle by puzzle, 95%
   interval.
2. Games: `hlg` (A) against `ce` (B), bare networks, the 800 positions of results/33-50
   (seed 0) twice with colours swapped, Elo for A, 95% interval clustered by position.
- both intervals exclude zero for `hlg`: better on this pair of runs, and worth a second
  seed before any longer run changes its loss;
- both exclude zero for `ce`: the one-hot loss stays, HL-Gauss is worse at this scale;
- anything else: no change of loss is supported.
The intervals cover the noise of the test sets, not of the training seed: one pair of
runs cannot by itself establish that one loss is better. Action accuracy, Kendall's tau,
blunders and calibration are reported without a rule.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_long_run import ROOT, _notebook  # noqa: E402
from build_mcts_match import BASE, POSITIONS, TEST_BAG  # noqa: E402
from build_search_both_range import repo_setup_cell  # noqa: E402

DIR = "kaggle_chess/notebooks/loss_ab"
KERNEL_ID = "nicolangileri/gpt-from-scratch-chess-loss-50m"
SHARDS = (0, 1, 2)
TRAIN_RECORDS = 50_121_317               # what the 50M run trained on (results/10)
VAL_RECORDS = 200_000
BATCH, MAX_STEPS, WARMUP = 1024, 48_828, 1_220
ARMS = {"ce": ["--loss", "ce"], "hlg": ["--loss", "hl_gauss", "--hl_sigma", "0.75"]}
END_H = 11.3                             # Kaggle kills at 12h
EVAL_RESERVE_H = 1.3                     # puzzles, move quality and the match


def data_cell() -> str:
    return f'''\
import glob, json, os, subprocess, sys, threading, time, urllib.request
END = T0 + {END_H} * 3600
hours_left = lambda: (END - time.time()) / 3600
DATA = "/kaggle/temp/data" if os.path.isdir("/kaggle/temp") else "/tmp/data"
os.makedirs(DATA, exist_ok=True)
urllib.request.urlretrieve("{TEST_BAG}", DATA + "/test.bag")
assert os.path.getsize(DATA + "/test.bag") == 148_297_469, "not the test shard"
urllib.request.urlretrieve("{BASE}puzzles.csv", DATA + "/puzzles.csv")

# One process per shard. Shard 0 gives its first {VAL_RECORDS:,} records to validation, as in
# every run so far; the parts are read back in shard order, so the training set is the
# 50M run's, row for row.
PACK = """
import os, sys, urllib.request
from src.chess_data import prepare_chessbench
i, data = int(sys.argv[1]), sys.argv[2]
bag = f"{{data}}/shard_{{i}}.bag"
urllib.request.urlretrieve(f"{BASE}train/action_value-{{i:05d}}-of-02148_data.bag", bag)
prepare_chessbench([bag], f"{{data}}/chess/shard_{{i:05d}}", keep_probs=True, report_every=10**12,
                   val_records={VAL_RECORDS} if i == 0 else 0)
os.remove(bag)
"""
packers = [subprocess.Popen([sys.executable, "-c", PACK, str(i), DATA]) for i in {list(SHARDS)}]
assert [p.wait() for p in packers] == [0] * {len(SHARDS)}, "a shard failed to pack"
size = lambda name: sum(os.path.getsize(f) for f in glob.glob(DATA + f"/chess/*/{{name}}.bin"))
assert size("train_buckets") == {TRAIN_RECORDS} and size("val_buckets") == {VAL_RECORDS}
assert size("train_probs") == 2 * {TRAIN_RECORDS}
print(f"[data] packed at {{(time.time() - T0) / 3600:.2f}}h", flush=True)
'''


def train_cell(seed: int) -> str:
    return f'''\
ARMS = {json.dumps(ARMS)}

def stream(name, proc):
    for line in proc.stdout:
        print(f"[{{name}}] {{line}}", end="", flush=True)

def launch(args, card, name):
    """One job on one card; returns its exit code. args start with -m or -c."""
    proc = subprocess.Popen([sys.executable, *args], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            env={{**os.environ, "CUDA_VISIBLE_DEVICES": str(card),
                                  "PYTHONUNBUFFERED": "1"}})
    reader = threading.Thread(target=stream, args=(name, proc), daemon=True)
    reader.start()
    try:
        code = proc.wait(timeout=max(1, END + 180 - time.time()))
    except subprocess.TimeoutExpired:
        proc.kill()
        code = "killed at the hard stop"
    reader.join(timeout=10)
    return code

def on_both(jobs):
    """{{name: args}} -> exit codes, job k on card k."""
    codes = {{}}
    def work(card, name, args):
        codes[name] = launch(args, card, name)
    threads = [threading.Thread(target=work, args=(c, n, a)) for c, (n, a) in enumerate(jobs.items())]
    for t in threads: t.start()
    for t in threads: t.join()
    return codes

def train_args(arm):
    return ["-m", "src.train_chess", "--config", "configs/chess.yaml", "--device", "cuda",
            "--data_dir", DATA + "/chess", "--out_dir", "run_" + arm, "--seed", "{seed}",
            "--max_steps", "{MAX_STEPS}", "--batch_size", "{BATCH}", "--warmup_steps", "{WARMUP}",
            "--compile", "true", "--max_ram_gb", "8",
            "--eval_interval", "4000", "--eval_iters", "50", "--log_interval", "1000",
            "--save_every", "4000",
            "--deadline_s", f"{{(hours_left() - {EVAL_RESERVE_H}) * 3600:.0f}}", *ARMS[arm]]

print(f"[session] training, deadline in {{hours_left() - {EVAL_RESERVE_H}:.2f}}h", flush=True)
codes = on_both({{arm: train_args(arm) for arm in ARMS}})
print(f"[session] trained at {{(time.time() - T0) / 3600:.2f}}h: {{codes}}", flush=True)
assert all(c == 0 for c in codes.values()), codes
'''


def eval_cell(seed: int) -> str:
    return f'''\
import torch
CKPT, finished = {{}}, True
for arm in ARMS:
    state = torch.load(f"run_{{arm}}/last.pt", map_location="cpu", weights_only=False)
    if state["next_step"] != {MAX_STEPS + 1}:
        print(f"[session] {{arm}} stopped at step {{state['next_step']}}: needs a resume session", flush=True)
        finished = False
        continue
    # The final weights, not chess_best.pt: see the builder. Without the optimizer.
    CKPT[arm] = f"chess_50M_{{arm}}_seed{seed}.pt"
    torch.save({{"model": state["model"], "cfg": state["cfg"], "num_buckets": state["num_buckets"],
                "step": state["next_step"] - 1, "val": state["best_val"]}}, CKPT[arm])

if finished:
    AGREE = ("import json, sys; from src.agreement_eval import run; "
             "json.dump(run(sys.argv[1], sys.argv[2], None, 'cuda'), open(sys.argv[3], 'w'), indent=1)")
    codes = on_both({{arm: ["-m", "src.puzzles_eval", "--ckpt", CKPT[arm], "--puzzles", DATA + "/puzzles.csv",
                           "--num", "10000", "--device", "cuda", "--out", f"puzzles_{{arm}}.json"]
                     for arm in ARMS}})
    print(f"[session] puzzles at {{(time.time() - T0) / 3600:.2f}}h: {{codes}}", flush=True)
    codes = on_both({{f"match{{i}}": ["-m", "src.match", "--a", CKPT["hlg"], "--b", CKPT["ce"], "--depth", "1",
                                   "--positions", "{POSITIONS}", "--slice", f"{{i}}/2", "--seed", "0",
                                   "--bag", DATA + "/test.bag", "--device", "cuda", "--threads", "2",
                                   "--hours", f"{{max(0.01, hours_left() - 0.3):.3f}}",
                                   "--out", f"match_hlg_vs_ce_part{{i}}.json"] for i in range(2)}})
    print(f"[session] games at {{(time.time() - T0) / 3600:.2f}}h: {{codes}}", flush=True)
    if hours_left() > 0.1:
        codes = on_both({{arm: ["-c", AGREE, CKPT[arm], DATA + "/test.bag", f"agreement_{{arm}}.json"]
                         for arm in ARMS}})
    print(f"[session] done at {{(time.time() - T0) / 3600:.2f}}h: {{codes}}", flush=True)
    for arm in ARMS:                       # the final weights are saved on their own
        for f in glob.glob(f"run_{{arm}}/*.pt"):
            os.remove(f)
'''


def build(out_dir: Path, seed: int = 1337) -> Path:
    out_dir.mkdir(exist_ok=True)
    (out_dir / "loss_ab_kernel.ipynb").write_text(json.dumps(_notebook(
        [repo_setup_cell(), data_cell(), train_cell(seed), eval_cell(seed)]), indent=1))
    kernel = KERNEL_ID + ("" if seed == 1337 else f"-seed{seed}")
    meta = json.loads((ROOT / "kaggle_chess" / "kernel-metadata.json").read_text())
    meta.update({"id": kernel, "title": kernel.split("/")[-1],
                 "code_file": "loss_ab_kernel.ipynb", "dataset_sources": [], "kernel_sources": []})
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1337, help="the same for both losses")
    a = ap.parse_args()
    build(ROOT / DIR, a.seed)
    print(f"wrote {DIR}/: {MAX_STEPS} steps x {BATCH} per loss, about 8h of training")


if __name__ == "__main__":
    main()
