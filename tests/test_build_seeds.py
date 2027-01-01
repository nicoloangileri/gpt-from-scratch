"""The Kaggle notebooks of the repeated trainings: what would waste a GPU session."""
import ast
import json
import os
import sys
import time
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle_chess"))
import build_seeds as bs  # noqa: E402

M100, M225 = (s["max_steps"] for s in bs.STAGES)


@pytest.fixture
def written(monkeypatch):
    """build_* without touching the repo: {folder: (cells, metadata)}."""
    out = {}

    def write(folder, code_file, cells, meta):
        out[folder.split("/")[-1]] = (cells, meta)
        return Path(folder)
    monkeypatch.setattr(bs, "_write", write)
    return out


def test_recipe_is_the_first_runs_one():
    """Steps and records from the logs of the 100M and 225M runs (results/11-13, 17)."""
    assert (M100, M225) == (97_656, 122_070)
    assert [s["records"] for s in bs.STAGES] == [75_076_713, 82_195_730]
    assert [len(s["shards"]) for s in bs.STAGES] == [6, 10]
    assert [(s["lr"], s["min_lr"]) for s in bs.STAGES] == [(1e-3, 1e-4), (5e-4, 5e-5)]
    assert 1337 not in bs.SEEDS and len(set(bs.SEEDS)) == len(bs.SEEDS)


def test_notebooks_parse_and_mount_what_they_need(written):
    bs.build_pack()
    bs.build_session(1, 1)
    bs.build_session(2, 2, 7.5)
    for cells, _ in written.values():
        for c in cells:
            ast.parse(c)
            assert "pip " not in c and "os.system" not in c
    ast.parse(written["seeds_pack"][0][1].split('ONE = """')[1].split('"""')[0])
    pack, first, second = (written[k][1] for k in ("seeds_pack", "seeds_1_1", "seeds_2_2"))
    assert pack["enable_gpu"] is False and first["enable_gpu"] is second["enable_gpu"] is True
    assert first["kernel_sources"] == [bs.PACK_ID]
    assert second["kernel_sources"] == [bs.PACK_ID, bs.session_id(2, 1)]
    ids = [m["id"] for _, m in written.values()]
    assert len(set(ids)) == 3 and all(m["title"] == m["id"].split("/")[1] for _, m in written.values())


def test_bad_sessions_are_refused(written):
    for args in [(1337, 1), (1, 0), (1, 1, 12.5), (1, 1, 0.1)]:
        with pytest.raises(SystemExit):
            bs.build_session(*args)


class Kaggle:
    """Runs the INPUTS and TRAIN cells with a fake torchrun that writes checkpoints."""

    def __init__(self, tmp_path, monkeypatch):
        self.root, self.monkeypatch = tmp_path, monkeypatch
        for s in bs.STAGES[-1]["shards"]:
            d = tmp_path / f"input/pack/packed/shard_{s:05d}"
            d.mkdir(parents=True)
            for f in ("states", "actions", "buckets"):
                (d / f"train_{f}.bin").write_bytes(b"x" * (s + 1))
        (tmp_path / "input/pack/packed/manifest.json").write_text("{}")

    def session(self, seed, k, hours=11.0, reach=None, prev=None):
        """`reach`: {stage: step it stops before}; a stage not named runs to its end."""
        work = self.root / f"work_{seed}_{k}"
        work.mkdir()
        self.monkeypatch.chdir(work)
        calls, scored = [], []

        def torchrun(args):
            val = lambda flag: args[args.index(flag) + 1]                       # noqa: E731
            run, last = val("--out_dir"), int(val("--max_steps"))
            stage = run.removeprefix("run_")
            calls.append((stage, args))
            source = next((val(f) for f in ("--resume", "--init_from") if f in args), None)
            assert source is None or os.path.exists(source), source
            step = (reach or {}).get(stage, last + 1)
            torch.save({"next_step": step}, run + "/last.pt")
            torch.save({"model": f"{stage} seed {seed} at {step}"}, run + "/chess_best.pt")

        small = [dict(s, records=sum(i + 1 for i in s["shards"])) for s in bs.STAGES]
        head = (f'SEED, SESSION, HOURS, BATCH = {seed}, {k}, {hours}, {bs.BATCH}\n'
                f'BASE, TMP = "x", "{work}/tmp"\nSTAGES = {json.dumps(small)}\n')
        real = str(self.root / "input")
        env = {"T0": time.time(), "MAX_RAM_GB": 9.9, "torchrun": torchrun}
        exec((head + bs.INPUTS).replace("/kaggle/input", real), env)
        definitions, loop = bs.TRAIN.split("progress, best =")
        exec(definitions, env)
        env["puzzles"] = lambda name, ckpt: scored.append((name, ckpt))
        exec("progress, best =" + loop, env)
        return calls, scored, work, env


@pytest.fixture
def kaggle(tmp_path, monkeypatch):
    return Kaggle(tmp_path, monkeypatch)


def flag(args, name):
    return args[args.index(name) + 1]


def test_first_session_trains_100M_then_starts_225M_from_its_best(kaggle):
    calls, scored, work, _ = kaggle.session(1, 1, reach={"225M": 35_000})
    assert [c[0] for c in calls] == ["100M", "225M"]
    a, b = calls[0][1], calls[1][1]
    assert "--init_from" not in a and "--resume" not in a
    assert flag(b, "--init_from") == "chess_100M_seed1.pt" and "--resume" not in b
    assert torch.load("chess_100M_seed1.pt")["model"].startswith("100M seed 1")
    assert (flag(a, "--max_steps"), flag(a, "--lr"), flag(a, "--warmup_steps")) == ("97656", "0.001", "2441")
    assert (flag(b, "--max_steps"), flag(b, "--lr"), flag(b, "--warmup_steps")) == ("122070", "0.0005", "3051")
    assert flag(a, "--seed") == flag(b, "--seed") == "1"
    assert scored == [("100M", "chess_100M_seed1.pt")]              # the unfinished one is not
    state = json.loads((work / "progress.json").read_text())["stages"]
    assert state["100M"]["done"] and not state["225M"]["done"] and state["225M"]["next_step"] == 35_000


def test_second_session_resumes_where_the_first_stopped(kaggle):
    _, _, work, _ = kaggle.session(1, 1, reach={"225M": 35_000})
    work.rename(kaggle.root / "input/s1")
    calls, scored, _, _ = kaggle.session(1, 2)
    assert [c[0] for c in calls] == ["225M"]                        # 100M is not trained again
    assert flag(calls[0][1], "--resume") == "run_225M/last.pt" and "--init_from" not in calls[0][1]
    assert scored == [("225M", "chess_225M_seed1.pt")]
    assert os.path.exists("chess_100M_seed1.pt") and os.path.exists("chess_225M_seed1.pt")


def test_a_session_cut_inside_100M_does_not_touch_225M(kaggle):
    calls, scored, work, _ = kaggle.session(2, 1, reach={"100M": 50_000})
    assert [c[0] for c in calls] == ["100M"] and not scored
    assert not os.path.exists("chess_100M_seed2.pt")
    work.rename(kaggle.root / "input/s1")
    calls, _, _, _ = kaggle.session(2, 2)
    assert [c[0] for c in calls] == ["100M", "225M"]
    assert flag(calls[0][1], "--resume") == "run_100M/last.pt"


def test_the_last_step_counts_as_done_only_when_it_ran(kaggle):
    """save_state(max_steps + 1) marks the end; stopping before the last step is not it."""
    calls, _, _, _ = kaggle.session(1, 1, reach={"100M": M100})
    assert len(calls) == 1 and not os.path.exists("chess_100M_seed1.pt")


def test_no_stage_starts_without_time(kaggle):
    calls, _, _, _ = kaggle.session(1, 1, hours=0.2)
    assert not calls


def test_the_wrong_input_is_refused(kaggle):
    with pytest.raises(AssertionError, match="session 2"):
        kaggle.session(1, 2)                                        # nothing attached
    _, _, work, _ = kaggle.session(1, 1)
    work.rename(kaggle.root / "input/s1")
    with pytest.raises(AssertionError, match="session 1"):
        kaggle.session(2, 1)                                        # something attached
    with pytest.raises(AssertionError, match="another seed"):
        kaggle.session(2, 2)                                        # seed 1's output


def test_each_stage_sees_its_own_shards(kaggle):
    from src.train_chess import _parts
    _, _, _, env = kaggle.session(1, 1)
    for stage in env["STAGES"]:
        assert len(_parts(Path(env["data_dir"](stage)), "train")) == len(stage["shards"])


def test_every_option_exists_in_the_config(kaggle):
    """An unknown --key is only reported by train_chess, so it would be lost here."""
    cfg = yaml.safe_load((ROOT / "configs/chess.yaml").read_text())
    own = {"config", "data_dir", "deadline_s", "save_every", "resume", "init_from"}
    for _, args in kaggle.session(1, 1)[0]:
        for name in (a[2:] for a in args if a.startswith("--")):
            assert name in own or name in cfg, name
