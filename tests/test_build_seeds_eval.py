"""The evaluation session of the repeated trainings: jobs, order and commands."""
import ast
import re
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle_chess"))
import build_seeds as bs  # noqa: E402
import build_seeds_eval as be  # noqa: E402

RUNS = (1337, 1, 2)


@pytest.fixture
def notebook(monkeypatch):
    got = {}
    monkeypatch.setattr(be, "_write", lambda folder, code, cells, meta: got.update(cells=cells, meta=meta))
    be.build(7.3, {1: 2, 2: 3})
    return got


@pytest.fixture
def env(notebook, tmp_path):
    """The jobs cell run on a folder with one file per checkpoint, nothing downloaded."""
    for size in ("100M", "225M"):
        for name in (f"chess_{size}.pt", f"chess_{size}_seed1.pt", f"chess_{size}_seed2.pt"):
            (tmp_path / name).write_text(name)
    cell = notebook["cells"][1].replace("/kaggle/input", str(tmp_path)).replace("/tmp/data", str(tmp_path / "data"))
    cell = re.sub(r"^urllib\.request\.urlretrieve.*$|^assert os\.path\.getsize.*$", "", cell, flags=re.M)
    out = {"T0": time.time()}
    exec(cell, out)
    return out


def test_notebook_parses_and_mounts_the_last_sessions(notebook):
    for c in notebook["cells"]:
        ast.parse(c)
        assert "pip " not in c
    assert notebook["meta"]["kernel_sources"] == [bs.session_id(1, 2), bs.session_id(2, 3)]
    assert notebook["meta"]["dataset_sources"] == [be.CHECKPOINTS_DATASET]


def test_every_measurement_of_the_rule_is_there_once():
    jobs = [tuple(j) for j in be.jobs()]
    assert len(set(jobs)) == len(jobs)
    assert {j[1:] for j in jobs if j[0] == "puzzles"} == {
        (size, seed, sims) for size in ("100M", "225M") for seed in (1, 2) for sims in (0, 8, 64)}
    assert {j[1:] for j in jobs if j[0] == "bare"} == {
        (a, b, p) for a, b in ((1337, 1), (1337, 2), (1, 2)) for p in (0, 1)}
    assert {j[1:] for j in jobs if j[0] == "search"} == {(s, p) for s in RUNS for p in range(8)}


def test_seeds_take_turns_so_a_deadline_hits_them_alike():
    played = [j[1] for j in be.jobs() if j[0] == "search"]
    for stop in range(len(played) + 1):
        counts = [played[:stop].count(s) for s in RUNS]
        assert max(counts) - min(counts) <= 1, (stop, counts)
    kinds = [j[0] for j in be.jobs()]
    assert kinds == sorted(kinds, key=["puzzles", "bare", "search"].index)


def test_commands_name_the_right_models_and_known_options(env):
    known = {m: set(re.findall(r'add_argument\("--(\w+)"', (ROOT / f"src/{m}.py").read_text()))
             for m in ("match", "mcts")}
    files = []
    for job in env["JOBS"]:
        args, out = env["command"](job)
        files.append(out)
        val = lambda f: args[args.index("--" + f) + 1]                          # noqa: E731
        name = lambda f: Path(val(f)).name                                      # noqa: E731
        assert {a[2:] for a in args if a.startswith("--")} <= known[args[0].split(".")[1]], args
        assert val("c_puct") == "0.3" and val("tau") == "0.05" and val("out") == out
        suffix = lambda seed: "" if seed == 1337 else f"_seed{seed}"            # noqa: E731
        if job[0] == "puzzles":
            assert name("ckpt") == f"chess_{job[1]}{suffix(job[2])}.pt" and val("sims") == str(job[3])
        elif job[0] == "bare":
            assert name("a") == f"chess_225M{suffix(job[1])}.pt" and name("b") == f"chess_225M{suffix(job[2])}.pt"
            assert val("depth") == "1" and "--a_sims" not in args and val("slice") == f"{job[3]}/2"
        else:
            assert name("a") == f"chess_100M{suffix(job[1])}.pt" and name("b") == f"chess_225M{suffix(job[1])}.pt"
            assert (val("a_sims"), val("b_sims"), val("slice")) == ("16", "8", f"{job[2]}/8")
    assert len(set(files)) == len(files)


def test_two_cards_share_the_list_and_stop_at_the_deadline(notebook, env, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    head, tail = notebook["cells"][2].split("todo, lock, codes =")
    exec(head, env)
    ran, lock = [], threading.Lock()

    def launch(args, card, name):
        with lock:
            ran.append((card, name))
            if len(ran) == 9:
                env["END"] = time.time()                            # the time is over
        time.sleep(0.01)
        return 0
    env["launch"] = launch
    exec("todo, lock, codes =" + tail, env)
    assert {c for c, _ in ran} == {0, 1} and len({n for _, n in ran}) == len(ran)
    assert 9 <= len(ran) <= 10 and len(env["todo"]) == len(env["JOBS"]) - len(ran)


def test_a_session_too_short_for_the_rule_is_refused(monkeypatch):
    monkeypatch.setattr(be, "_write", lambda *a: None)
    for hours in (2.5, 12):
        with pytest.raises(SystemExit):
            be.build(hours, {1: 2, 2: 2})
