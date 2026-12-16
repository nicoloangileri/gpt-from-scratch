"""results/51: one-hot loss against HL-Gauss on 50M examples, with the rule fixed in
kaggle_chess/build_loss_ab.py before the session.

    python results/analyze_loss_ab.py

`hlg` minus `ce` on the 10,000 test puzzles, paired puzzle by puzzle, and the Elo of `hlg`
over the 800 positions, clustered by position. Both 95% intervals cover the noise of the
test sets, not of the training run. The third puzzle file is a check added afterwards: the
50M model of results/10, same settings as `ce` but other batches and library versions, run
through today's evaluator. It shows how far two runs with the same loss can be apart.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze_search_data_match import clustered  # noqa: E402

RULE = {("for", "for"): "HL-Gauss is better on this pair of runs, and worth a second seed",
        ("against", "against"): "the one-hot loss stays, HL-Gauss is worse at this scale"}
OTHERWISE = "no change of loss is supported"


def side(low: float, high: float) -> str:
    return "for" if low > 0 else "against" if high < 0 else "contains"


def paired(a: dict, b: dict) -> dict:
    """Puzzle points of a minus b, with the 95% interval over the same puzzles."""
    assert a.keys() == b.keys()
    d = np.array([a[k] - b[k] for k in a], dtype=np.float64)
    half = 1.96 * d.std() / np.sqrt(len(d))
    return {"points": round(100 * d.mean(), 2), "low": round(100 * (d.mean() - half), 2),
            "high": round(100 * (d.mean() + half), 2),
            "only_a_solves": int((d == 1).sum()), "only_b_solves": int((d == -1).sum())}


def main() -> None:
    load = lambda name: json.loads((HERE / name).read_text())            # noqa: E731
    puzzles = {k: {r["id"]: r["solved"] for r in load(f"51_puzzles_50M_{k}.json")["rows"]}
               for k in ("ce", "hlg", "first_run")}
    parts = [load(f"51_match_hlg_vs_ce_part{i}.json") for i in range(2)]
    assert all(p["a"] == "chess_50M_hlg_seed1337.pt" and p["a_depth"] == p["b_depth"] == 1
               for p in parts)
    diff = paired(puzzles["hlg"], puzzles["ce"])
    games = clustered(parts[0]["results"] + parts[1]["results"])
    sides = (side(diff["low"], diff["high"]), side(games["elo_low"], games["elo_high"]))
    out = {"solved_pct": {k: round(100 * sum(v.values()) / len(v), 2) for k, v in puzzles.items()},
           "puzzles_hlg_minus_ce": diff, "games_hlg_vs_ce": games,
           "intervals": {"puzzles": sides[0], "games": sides[1]},
           "verdict": RULE.get(sides, OTHERWISE),
           "move_quality": {k: load(f"51_agreement_50M_{k}.json") for k in ("ce", "hlg")},
           "check_not_in_the_rule": {"ce_minus_first_run": paired(puzzles["ce"], puzzles["first_run"]),
                                     "hlg_minus_first_run": paired(puzzles["hlg"], puzzles["first_run"])}}
    print(json.dumps(out, indent=1))
    (HERE / "51_loss_ab_analysis.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
