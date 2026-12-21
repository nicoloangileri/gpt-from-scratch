"""The Kaggle notebook of the 512-against-128 match: what would fail on the GPU session."""
import ast
import json
import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle_chess"))
import build_mcts512_match as bm  # noqa: E402


@pytest.fixture
def nb(tmp_path):
    bm.build(11.5, tmp_path)
    cells = ["".join(c["source"]) for c in
             json.loads((tmp_path / "mcts512_match_kernel.ipynb").read_text())["cells"]]
    return cells, json.loads((tmp_path / "kernel-metadata.json").read_text())


def test_notebook_parses_and_is_a_new_gpu_kernel_without_pip(nb):
    cells, meta = nb
    for c in cells:
        ast.parse(c)
    assert meta["id"] == bm.KERNEL_ID and meta["enable_gpu"] is True
    assert set(meta["kernel_sources"]) == {bm.W1B_KERNEL, bm.ONE_B_KERNEL}
    assert "pip" not in cells[0] and '"src/mcts.py"' in cells[0]
    assert "T0 + 11.42 * 3600" in cells[1]


def test_four_jobs_share_the_positions_and_the_two_cards(nb):
    launched = []
    exec(nb[0][-1], {"time": time, "os": os, "T0": time.time(), "hours_left": lambda: 11.0,
                     "ONE_B": "1b.pt", "W1B": "w1b.pt", "DATA": "/d", "finish": lambda p, r: 0,
                     "launch": lambda a, card, name: launched.append((card, a, name)) or (None, None)})
    val = lambda a, f: a[a.index(f) + 1]                       # noqa: E731
    assert [c for c, _, _ in launched] == [0, 1, 0, 1]
    assert {val(a, "--slice") for _, a, _ in launched} == {"0/4", "1/4", "2/4", "3/4"}
    assert len({val(a, "--out") for _, a, _ in launched}) == 4
    for _, a, _ in launched:
        assert val(a, "--a_sims") == "512" and val(a, "--b_sims") == "128"
        assert val(a, "--a") == val(a, "--b") == "w1b.pt"       # the root fine-tune
        assert val(a, "--a_leaf") == val(a, "--b_leaf") == "1b.pt"
        assert val(a, "--c_puct") == "0.3" and val(a, "--tau") == "0.05"
        assert val(a, "--positions") == "800" and val(a, "--seed") == "0"
        assert 10.8 < float(val(a, "--hours")) < 11.0
