"""The Kaggle notebook of the search-on-both-sides match: what would fail on the GPU session."""
import ast
import json
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle_chess"))
import build_search_both_match as bm  # noqa: E402


@pytest.fixture
def nb(tmp_path):
    bm.build(11.4, tmp_path)
    cells = ["".join(c["source"]) for c in
             json.loads((tmp_path / "search_both_match_kernel.ipynb").read_text())["cells"]]
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    return cells, meta


def run(cell, hours):
    launched = []
    env = {"time": time, "T0": time.time(), "threading": threading, "json": json,
           "hours_left": hours, "ONE_B": "1b.pt", "W1B": "w1b.pt", "DATA": "/d",
           "one": lambda pattern: pattern,
           "launch": lambda args, card, name: launched.append((card, args, name)) or (None, None),
           "finish": lambda p, r: 0}
    exec(cell, env)
    return launched, env


def test_notebook_parses_and_is_a_new_gpu_kernel(nb):
    cells, meta = nb
    for c in cells:
        ast.parse(c)
    assert meta["id"] == bm.KERNEL_ID and meta["enable_gpu"] is True
    assert {bm.BASE_KERNEL, bm.ONE_B_KERNEL, bm.W1B_KERNEL} == set(meta["kernel_sources"])
    assert '"src/mcts.py"' in cells[0] and '"src/match.py"' in cells[0]
    assert "T0 + 11.32 * 3600" in cells[1]


def test_the_matches_fixed_before_the_session(nb):
    launched, env = run(nb[0][-1], lambda: 11.0)
    val = lambda a, f: a[a.index(f) + 1]                       # noqa: E731
    by_name = {name: (card, args) for card, args, name in launched}
    assert set(by_name) == {"match_q1_500M_sims16_vs_1B_sims8_part0",
                            "match_q2_500M_sims32_vs_1B_sims8_part0"}
    for want_card, (name, sims) in enumerate([("match_q1_500M_sims16_vs_1B_sims8_part0", "16"),
                                              ("match_q2_500M_sims32_vs_1B_sims8_part0", "32")]):
        card, a = by_name[name]
        assert card == want_card and val(a, "--slice") == "0/1"
        assert val(a, "--a") == env["CKPT"]["500M"] and val(a, "--a_sims") == sims
        assert val(a, "--b") == env["CKPT"]["1B"] == "1b.pt" and val(a, "--b_sims") == "8"
        assert val(a, "--c_puct") == "0.3" and val(a, "--tau") == "0.05"
        assert val(a, "--positions") == "800" and val(a, "--seed") == "0"
        assert "--a_leaf" not in a and "--b_leaf" not in a      # one network per side
        assert float(val(a, "--hours")) < 11.0
    assert "chess_best.pt" in env["CKPT"]["500M"] and "500m" in env["CKPT"]["500M"]


def test_nothing_starts_past_the_deadline(nb):
    launched, env = run(nb[0][-1], lambda: 0.1)
    assert launched == [] and all(v == "not started: deadline" for v in env["codes"].values())
