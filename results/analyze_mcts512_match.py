"""results/53: the match of kaggle_chess/build_mcts512_match.py, 512 simulations against
128, with the rule fixed in that builder before the games.

    python results/analyze_mcts512_match.py

Elo for the 512 side and a 95% interval clustered by position (the two games of a
position are averaged first), as in results/39-51.
"""
from __future__ import annotations

import json
from pathlib import Path

from analyze_search_data_match import clustered

HERE = Path(__file__).resolve().parent
PARTS = [f"53_match_mcts512_vs_mcts128_part{i}.json" for i in range(4)]


def main() -> None:
    parts = [json.loads((HERE / f).read_text()) for f in PARTS]
    for i, d in enumerate(parts):
        assert (d["a_sims"], d["b_sims"], d["slice"]) == (512, 128, f"{i}/4")
        assert (d["c_puct"], d["tau"], d["seed"]) == (0.3, 0.05, 0)
        assert d["a"] == d["b"] and d["a_leaf"] == d["b_leaf"]
    s = clustered([r for d in parts for r in d["results"]])

    def mean(side: str, key: str) -> float:
        moves = sum(d[side]["moves"] for d in parts)
        return sum(d[side][key] * d[side]["moves"] for d in parts) / moves

    out = {"a": "the bot at 512 simulations", "b": "the bot at 128", "files": PARTS, **s,
           "verdict": ("build the bot's GPU session at 512" if s["elo_low"] > 0
                       else "the bot stays where it is"),
           "parts_elo": [clustered(d["results"])["elo"] for d in parts],
           "network_calls_per_move": {"512": round(mean("a_time", "network_calls_mean"), 1),
                                      "128": round(mean("b_time", "network_calls_mean"), 1)},
           "seconds_per_move_two_processes_a_card": {"512": round(mean("a_time", "mean_s"), 2),
                                                     "128": round(mean("b_time", "mean_s"), 2)},
           "job_seconds": [d["seconds"] for d in parts]}
    print(json.dumps(out, indent=1))
    (HERE / "53_mcts512_match_analysis.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
