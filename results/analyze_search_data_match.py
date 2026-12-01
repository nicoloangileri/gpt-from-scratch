"""results/48: the two matches of kaggle_chess/build_search_data_match.py, with the rule
fixed in that builder before the games.

    python results/analyze_search_data_match.py

Elo for A (the side with search) and a 95% interval clustered by position: the two games
of a position (colours swapped, consecutive in `results`) are averaged first, and the
standard error is taken over positions, as in results/39-46.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAIRS = {
    "p1": {"a": "500M", "a_sims": 8, "b": "1B",
           "files": ["48_match_p1_500M_sims8_vs_1B.json"],
           "puzzles": "500M at 8 simulations 66.80% against 1B bare 66.85% (results/47)"},
    "p2": {"a": "100M", "a_sims": 256, "b": "225M",
           "files": ["48_match_p2_100M_sims256_vs_225M_part0.json",
                     "48_match_p2_100M_sims256_vs_225M_part1.json"],
           "puzzles": "100M at 256 simulations 56.2% against 225M bare 59.0% (results/47)"},
}
RULE = {
    ("p1", "contains"): "the puzzle exchange rate holds over the board",
    ("p1", "for"): "search is worth more in games than on puzzles",
    ("p1", "against"): "search is worth less in games than on puzzles",
    ("p2", "contains"): "the games cannot tell the two sides apart, which the puzzles did",
    ("p2", "for"): "search is worth more in games than on puzzles",
    ("p2", "against"): "the games agree with the puzzles that search did not buy the doubling",
}


def elo(score: float) -> float:
    score = min(max(score, 1e-3), 1 - 1e-3)
    return -400.0 * math.log10(1.0 / score - 1.0)


def clustered(results: list[float]) -> dict:
    x = np.asarray(results, dtype=np.float64)
    if len(x) % 2:
        raise ValueError("a position with one game")
    per_pos = x.reshape(-1, 2).mean(axis=1)
    s = float(per_pos.mean())
    se = float(per_pos.std(ddof=0) / math.sqrt(len(per_pos)))
    return {"positions": len(per_pos), "games": len(x), "wins": int((x == 1).sum()),
            "draws": int((x == 0.5).sum()), "losses": int((x == 0).sum()),
            "score": round(s, 4), "elo": round(elo(s), 1),
            "elo_low": round(elo(s - 1.96 * se), 1), "elo_high": round(elo(s + 1.96 * se), 1)}


def main() -> None:
    out = {}
    for name, p in PAIRS.items():
        results, a_time, b_time, seconds = [], [], [], 0
        for f in p["files"]:
            d = json.loads((HERE / f).read_text())
            assert d["a_sims"] == p["a_sims"] and d["b_sims"] == 0
            results += d["results"]
            a_time.append(d["a_time"])
            b_time.append(d["b_time"])
            seconds += d["seconds"]
        s = clustered(results)
        side = ("contains" if s["elo_low"] <= 0 <= s["elo_high"]
                else "for" if s["elo_low"] > 0 else "against")
        moves = lambda ts: sum(t["moves"] for t in ts)                   # noqa: E731
        mean = lambda ts, k: sum(t[k] * t["moves"] for t in ts) / moves(ts)  # noqa: E731
        out[name] = {"a": f'{p["a"]} at {p["a_sims"]} simulations', "b": f'{p["b"]} bare',
                     "puzzles": p["puzzles"], "files": p["files"], **s,
                     "interval": side, "verdict": RULE[(name, side)],
                     "a_seconds_per_move": round(mean(a_time, "mean_s"), 4),
                     "b_seconds_per_move": round(mean(b_time, "mean_s"), 4),
                     "a_network_calls_per_move": round(mean(a_time, "network_calls_mean"), 1),
                     "gpu_seconds": seconds}
        print(name, json.dumps(out[name], indent=1))
    (HERE / "48_search_data_match_analysis.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
