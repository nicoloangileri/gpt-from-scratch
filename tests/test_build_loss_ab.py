"""The Kaggle notebook of the two-loss run: what would fail on the GPU session."""
import ast
import json
import sys
import threading
import time
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle_chess"))
import build_loss_ab as bm  # noqa: E402


@pytest.fixture
def nb(tmp_path):
    bm.build(tmp_path)
    cells = ["".join(c["source"]) for c in
             json.loads((tmp_path / "loss_ab_kernel.ipynb").read_text())["cells"]]
    return cells, json.loads((tmp_path / "kernel-metadata.json").read_text())


def train_jobs(cell):
    env = {"time": time, "T0": time.time(), "threading": threading, "DATA": "/d",
           "hours_left": lambda: 11.0}
    head, tail = cell.split("print(f\"[session] training")
    exec(head, env)
    return {arm: env["train_args"](arm) for arm in env["ARMS"]}


def test_notebook_parses_and_installs_nothing(nb):
    cells, meta = nb
    for c in cells:
        ast.parse(c)
        assert "pip " not in c and "os.system" not in c
    ast.parse(cells[1].split('PACK = """')[1].split('"""')[0])
    assert meta["id"] == bm.KERNEL_ID and meta["enable_gpu"] is True
    assert meta["dataset_sources"] == [] == meta["kernel_sources"]


def test_the_arms_differ_only_in_the_loss(nb):
    jobs = train_jobs(nb[0][2])
    strip = lambda a: [x for i, x in enumerate(a) if x not in ("--loss", "--hl_sigma")       # noqa: E731
                       and a[i - 1] not in ("--loss", "--hl_sigma", "--out_dir")]
    assert strip(jobs["ce"]) == strip(jobs["hlg"])
    val = lambda a, f: a[a.index(f) + 1]                       # noqa: E731
    assert val(jobs["ce"], "--loss") == "ce" and val(jobs["hlg"], "--loss") == "hl_gauss"
    assert val(jobs["ce"], "--out_dir") != val(jobs["hlg"], "--out_dir")


def test_every_option_exists_in_the_config(nb):
    """An unknown --key is only a warning in train_chess, so it would be lost here."""
    cfg = yaml.safe_load((ROOT / "configs/chess.yaml").read_text())
    own = {"config", "data_dir", "deadline_s", "save_every"}
    for args in train_jobs(nb[0][2]).values():
        for flag in (a[2:] for a in args if a.startswith("--")):
            assert flag in own or flag in cfg, flag


def test_final_weights_are_compared_with_the_rules_settings(nb):
    cell = nb[0][3]
    assert "chess_best.pt\"" not in cell and "last.pt" in cell
    assert f'!= {bm.MAX_STEPS + 1}' in cell                    # what save_state writes at the end
    assert '"--a", CKPT["hlg"], "--b", CKPT["ce"]' in cell and '"--positions", "800"' in cell


def test_another_seed_is_another_kernel(tmp_path):
    bm.build(tmp_path, seed=7)
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert meta["id"].endswith("-seed7") and meta["title"] == meta["id"].split("/")[1]
