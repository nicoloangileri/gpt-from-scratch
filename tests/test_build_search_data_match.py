"""The Kaggle notebook of the search-against-data match: what would fail on the GPU session."""
import ast
import json
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle_chess"))
import build_search_data_match as dm  # noqa: E402


@pytest.fixture
def nb(tmp_path):
    dm.build(11.4, tmp_path)
    cells = ["".join(c["source"]) for c in
             json.loads((tmp_path / "search_data_match_kernel.ipynb").read_text())["cells"]]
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
    assert meta["id"] == dm.KERNEL_ID and meta["enable_gpu"] is True
    assert meta["dataset_sources"] == [dm.CHECKPOINTS_DATASET]
    assert {dm.BASE_KERNEL, dm.ONE_B_KERNEL, dm.W1B_KERNEL} == set(meta["kernel_sources"])
    assert '"src/mcts.py"' in cells[0] and '"src/match.py"' in cells[0]
    assert "T0 + 11.32 * 3600" in cells[1]


def test_the_pairs_fixed_from_the_curves(nb):
    launched, env = run(nb[0][-1], lambda: 11.0)
    val = lambda a, f: a[a.index(f) + 1]                       # noqa: E731
    by_name = {name: (card, args) for card, args, name in launched}
    assert set(by_name) == {"match_p1_500M_sims8_vs_1B_part0",
                            "match_p2_100M_sims256_vs_225M_part0",
                            "match_p2_100M_sims256_vs_225M_part1"}
    card, a = by_name["match_p1_500M_sims8_vs_1B_part0"]
    assert card == 0 and val(a, "--slice") == "0/1"
    assert val(a, "--a") == env["CKPT"]["500M"] and val(a, "--a_sims") == "8"
    assert val(a, "--b") == env["CKPT"]["1B"] and val(a, "--b_sims") == "0"
    for part, (want_card, want_slice) in enumerate([(1, "0/2"), (0, "1/2")]):
        card, a = by_name[f"match_p2_100M_sims256_vs_225M_part{part}"]
        assert card == want_card and val(a, "--slice") == want_slice
        assert val(a, "--a") == env["CKPT"]["100M"] and val(a, "--a_sims") == "256"
        assert val(a, "--b") == env["CKPT"]["225M"] and val(a, "--b_sims") == "0"
    for _, a, _ in launched:
        assert val(a, "--c_puct") == "0.3" and val(a, "--tau") == "0.05"
        assert val(a, "--positions") == "800" and val(a, "--seed") == "0"
        assert "--a_leaf" not in a and "--b_leaf" not in a      # one network per side
        assert float(val(a, "--hours")) < 11.0


def test_pair_1_runs_before_pair_2_on_card_0(nb):
    launched, _ = run(nb[0][-1], lambda: 11.0)
    card0 = [name for card, _, name in launched if card == 0]
    assert card0 == ["match_p1_500M_sims8_vs_1B_part0", "match_p2_100M_sims256_vs_225M_part1"]


def test_nothing_starts_past_the_deadline(nb):
    launched, env = run(nb[0][-1], lambda: 0.1)
    assert launched == [] and all(v == "not started: deadline" for v in env["codes"].values())


def test_zero_simulations_is_the_bare_network():
    """B plays src/mcts.py at 0 simulations: the argmax of Q, results/47's 'none'."""
    src = (ROOT / "src" / "mcts.py").read_text()
    assert "if self.sims == 0:\n            return root.moves[int(root.q.argmax())]" in src
