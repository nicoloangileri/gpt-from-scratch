"""One GPU session: does one doubling of simulations for one doubling of data hold elsewhere?

    python kaggle_chess/build_search_both_range.py --quota_h 11.4
    kaggle kernels push -p kaggle_chess/notebooks/search_both_range/

results/49 found, with search on both sides, that the 500M model at 16 simulations ties
the 1B model at 8 (-4 Elo, -17 to +9): one doubling of simulations for one doubling of
data, measured at one point. Two more points, each fixed before this session:

1. **Lower: 225M at 16 simulations against 500M at 8**, the doubling of data before
   (2.2x the examples).
2. **Higher: 500M at 32 simulations against 1B at 16**, the same doubling of data with
   twice the search on both sides.

Side A is the smaller model with twice the simulations, B the larger one. The base
models only (no puzzle fine-tune), the same network at the root and at the leaves, c 0.3
and prior temperature 0.05 on both sides, as in results/47-49. The 800 positions of
results/33-49 (seed 0), each played twice with colours swapped. One match per card: from
results/49, about 6.6 hours for the lower one; the higher one costs about 0.41 s per
move pair against 0.34 for results/49's 32-against-8, which took 10.4 hours, so the
deadline stops it cleanly between positions, after about 700 of the 800.

Decided before the games, for each match, from A's Elo and its 95% interval clustered by
position (the two games of each position):
- the interval contains zero: one doubling of simulations buys one doubling of data at
  that point too;
- it excludes zero against A: there a doubling of simulations buys less than the
  doubling of data;
- it excludes zero in A's favour: there it buys more.
If both intervals contain zero, the one-for-one exchange of results/49 holds over the
range from 225M to 1B examples and from 8 to 32 simulations. No prediction is made about
the size of either effect.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_long_run import ROOT, _notebook  # noqa: E402
from build_mcts_match import (MCTS_SOURCES, ONE_B_KERNEL, POSITIONS,  # noqa: E402
                              W1B_KERNEL, start_cell)
from build_search_curve import BASE_KERNEL, CHECKPOINTS_DATASET  # noqa: E402

DIR = "kaggle_chess/notebooks/search_both_range"
KERNEL_ID = "nicolangileri/gpt-from-scratch-chess-search-both-range-b"
REPO = "nicoloangileri/gpt-from-scratch"
CHESS_VERSION = "1.11.2"                                # the version the tests run with
CHESS_SDIST = ("https://files.pythonhosted.org/packages/93/09/7d04d7581ae3bb8b598017941781bceb"
               "7959dd1b13e3ebf7b6a2cd843bc9/chess-1.11.2.tar.gz")
CHESS_SHA256 = "a8b43e5678fdb3000695bdaa573117ad683761e5ca38e591c4826eba6d25bb39"
PAIRS = {"r1": ("225M", 16, "500M", 8), "r2": ("500M", 32, "1B", 16)}   # A, sims, B, sims
C_PUCT, TAU = 0.3, 0.05
END_BEFORE_QUOTA_H = 0.08
MATCH_EARLY_H = 0.10                     # a match's deadline, before the session's


def match_cell() -> str:
    return f'''\
CKPT = {{"1B": ONE_B,
        "500M": one("/kaggle/input/**/{BASE_KERNEL.split("/")[1]}/**/chess_best.pt"),
        "225M": one("/kaggle/input/**/{CHECKPOINTS_DATASET.split("/")[1]}/**/chess_225M.pt")}}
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

QUEUES = [[("r1", 0, "0/1")],                         # card 0: 225M 16 against 500M 8
          [("r2", 0, "0/1")]]                         # card 1: 500M 32 against 1B 16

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


def repo_setup_cell(sources: list[str] = MCTS_SOURCES) -> str:
    """Fetch src/ from the public repo at the commit checked out here, not inline.

    On 14/12 short probe notebooks with this kernel's inputs and the same two T4s started
    within a minute, while the probes that ran `pip install` waited: two were cancelled in
    the queue, the third started more than four hours later, and this kernel had waited
    eight days. The cause on Kaggle's side is not known. So nothing is installed: the
    sources come by tarball at the exact commit and python-chess (pure Python) from its
    PyPI sdist, each checked against a SHA-256 fixed here before anything runs.
    """
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], check=True,
                            capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", *sources],
                           check=True, capture_output=True, text=True).stdout.strip()
    if dirty:
        raise SystemExit(f"the sources differ from {commit[:7]}: commit and push it first")
    sha = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in sources}
    return f'''\
import hashlib, io, os, sys, tarfile, time, urllib.request
T0 = time.time()                      # the session clock starts here
def fetch(url, digest):
    raw = urllib.request.urlopen(url, timeout=120).read()
    assert hashlib.sha256(raw).hexdigest() == digest, url
    return tarfile.open(fileobj=io.BytesIO(raw))
with fetch("{CHESS_SDIST}", "{CHESS_SHA256}") as tar:
    tar.extractall("/kaggle/temp/pychess", members=[m for m in tar.getmembers()
                   if m.name.startswith("chess-{CHESS_VERSION}/chess/")], filter="data")
sys.path.insert(0, "/kaggle/temp/pychess/chess-{CHESS_VERSION}")
os.environ["PYTHONPATH"] = "/kaggle/temp/pychess/chess-{CHESS_VERSION}"   # for the match subprocesses
import chess; assert chess.__version__ == "{CHESS_VERSION}"
COMMIT = "{commit}"
_SHA = {json.dumps(sha, indent=1)}
raw = urllib.request.urlopen(f"https://codeload.github.com/{REPO}/tar.gz/{{COMMIT}}", timeout=120).read()
with tarfile.open(fileobj=io.BytesIO(raw)) as tar:   # GitHub tarballs are not byte-stable: check per file
    top = tar.getnames()[0].split("/")[0]
    for path, digest in _SHA.items():
        data = tar.extractfile(f"{{top}}/{{path}}").read()
        assert hashlib.sha256(data).hexdigest() == digest, path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        open(path, "wb").write(data)
print("wrote", len(_SHA), "files from", COMMIT[:7])
'''


def build(quota_h: float, out_dir: Path) -> Path:
    end_h = round(quota_h - END_BEFORE_QUOTA_H, 2)
    if not 4 <= end_h <= 11.5:
        raise SystemExit(f"--quota_h {quota_h}: jobs would end at {end_h}h")
    out_dir.mkdir(exist_ok=True)
    (out_dir / "search_both_range_kernel.ipynb").write_text(json.dumps(_notebook(
        [repo_setup_cell(), start_cell(end_h), match_cell()]), indent=1))
    meta = json.loads((ROOT / "kaggle_chess" / "kernel-metadata.json").read_text())
    meta.update({"id": KERNEL_ID, "title": KERNEL_ID.split("/")[-1],
                 "code_file": "search_both_range_kernel.ipynb",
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
