"""The rule of the repeated trainings, on numbers worked out by hand."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "results"))
import analyze_seeds as az  # noqa: E402


def solved(small, large):
    return {"100M": dict(zip((1337, 1, 2), small)), "225M": dict(zip((1337, 1, 2), large))}


def test_limit_between_two_runs():
    # deviations 1 and 2: pooled sqrt(2.5) = 1.581, limit 2.776 * 1.581 * sqrt(2) = 6.207
    r = az.bare_puzzles(solved([49, 50, 51], [58, 60, 62]))
    assert r["sd"] == {"100M": 1.0, "225M": 2.0} and r["pooled_sd"] == 1.58
    assert r["limit_between_two_single_runs"] == pytest.approx(6.21, abs=0.01)
    assert [g["told_apart"] for g in r["gaps"].values()] == [True, False, False]


def test_runs_that_agree_tell_every_gap_apart():
    r = az.bare_puzzles(solved([49, 49.4, 49.8], [60, 60.4, 60.8]))
    assert all(g["told_apart"] for g in r["gaps"].values())


def curves(gains_small, gains_large, small=48.0, large=59.0):
    row = lambda start, g: {0: start, 8: start + 3, 64: start + g}              # noqa: E731
    return {"100M": {s: row(small, g) for s, g in zip((1337, 1, 2), gains_small)},
            "225M": {s: row(large, g) for s, g in zip((1337, 1, 2), gains_large)}}


def test_same_gain_at_both_sizes():
    r = az.search_gain(curves([6, 7, 8], [6, 7, 8]))
    # deviation 1 in both groups: half width 2.776 * sqrt(2/3) = 2.267
    assert r["difference_of_mean_gains"] == [0.0, -2.27, 2.27]
    assert r["search_adds_the_same"] and r["search_does_not_close_the_gap"]


def test_a_difference_is_not_the_same():
    assert not az.search_gain(curves([9, 9.1, 9.2], [6, 6.1, 6.2]))["search_adds_the_same"]
    # contains zero only because the runs scatter, but the difference is over 2 points
    assert not az.search_gain(curves([4, 9, 14], [3, 6, 9]))["search_adds_the_same"]


def test_one_seed_that_closes_the_gap_is_enough_to_fail():
    r = az.search_gain(curves([6, 7, 12], [6, 7, 8]))
    assert r["small_with_search_below_large_without"] == {1337: True, 1: True, 2: False}
    assert not r["search_does_not_close_the_gap"]


def test_games_rule_needs_all_three_seeds():
    lost, even = [0.0, 0.0, 0.5, 0.0] * 50, [1.0, 0.0, 0.5, 0.5] * 50
    assert az.both_search({1337: lost, 1: lost, 2: lost})["data_worth_more_than_search"]
    assert not az.both_search({1337: lost, 1: lost, 2: even})["data_worth_more_than_search"]


def test_whole_analysis_reads_the_files_the_sessions_write(tmp_path, monkeypatch, capsys):
    """File names as build_seeds and build_seeds_eval write them, with the 52_ prefix."""
    sys.path.insert(0, str(ROOT / "kaggle_chess"))
    import build_seeds_eval as be
    write = lambda name, d: (tmp_path / name).write_text(json.dumps(d))         # noqa: E731
    write("17_eval_on_kaggle.json", {f"chess_{s}.pt": {"puzzles": {"solved": n, "attempted": 10_000}}
                                     for s, n in (("100M", 4915), ("225M", 6029))})
    for size, base in (("100M", 960), ("225M", 1180)):
        for seed in (1, 2):
            write(f"52_puzzles_{size}_seed{seed}.json", {"solved": base * 5, "attempted": 10_000})
        for sims in (0, 8, 64):
            write(f"47_curve_{size}_sims{sims}.json", {"solved": base + sims, "attempted": 2000, "sims": sims})
    for kind, *rest in be.jobs():
        if kind == "puzzles":
            size, seed, sims = rest
            write(f"52_curve_{size}_seed{seed}_sims{sims}.json",
                  {"solved": {"100M": 950, "225M": 1170}[size] + sims, "attempted": 2000, "sims": sims})
        elif kind == "bare":
            write(f"52_match_225M_seed{rest[0]}_vs_seed{rest[1]}_part{rest[2]}.json", {"results": [1.0, 0.0] * 5})
        elif rest[1] < 5:                                            # the deadline cut the others
            write(f"52_match_seed{rest[0]}_100M_sims16_vs_225M_sims8_part{rest[1]}.json",
                  {"results": [0.0, 0.5] * 10})
    monkeypatch.setattr(az, "HERE", tmp_path)
    az.main()
    capsys.readouterr()
    out = json.loads((tmp_path / "52_seeds_analysis.json").read_text())
    assert out["1_puzzles"]["runs"]["100M"] == {"1337": 49.15, "1": 48.0, "2": 48.0}
    assert out["2_search"]["search_adds_the_same"] is True
    assert all(g["positions"] == 50 for g in out["3_both_search"]["games"].values())
    assert set(out["4_between_225M_runs"]) == {"1337 against 1", "1337 against 2", "1 against 2"}
