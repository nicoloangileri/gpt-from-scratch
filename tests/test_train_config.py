"""Command-line overrides of the YAML, shared by src/train.py and src/train_chess.py."""
import pytest

from src.train import apply_overrides


def config():
    return {"device": "cuda", "max_steps": 40_000, "lr": 1e-3, "compile": False, "puzzle_dir": ""}


def test_both_spellings_land_and_keep_the_type():
    cfg = config()
    apply_overrides(cfg, ["--device=cpu", "--max_steps", "10", "--lr=3e-4", "--compile", "true"], "x")
    assert cfg == {"device": "cpu", "max_steps": 10, "lr": 3e-4, "compile": True, "puzzle_dir": ""}
    apply_overrides(cfg, ["--compile=false", "--puzzle_dir", "a=b"], "x")
    assert cfg["compile"] is False and cfg["puzzle_dir"] == "a=b"


def test_an_unknown_key_is_reported_and_the_rest_still_lands(capsys):
    cfg = config()
    apply_overrides(cfg, ["--max_step", "5", "--device", "cpu"], "configs/chess.yaml")
    assert "--max_step ignored (not in configs/chess.yaml)" in capsys.readouterr().out
    assert cfg == {**config(), "device": "cpu"}


@pytest.mark.parametrize("overrides", [["--compile"], ["--compile", "--max_steps", "10"]])
def test_a_key_without_a_value_stops_the_run(overrides):
    """It used to be dropped, or to take the next option as its value."""
    with pytest.raises(SystemExit, match="--compile needs a value"):
        apply_overrides(config(), overrides, "x")
