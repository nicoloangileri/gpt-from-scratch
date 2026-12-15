"""results/50: the two matches of kaggle_chess/build_search_both_range.py, with the rule
fixed in that builder before the games.

    python results/analyze_search_both_range.py

In each match the smaller model with twice the simulations (A) plays the larger one (B):
r1 is 225M at 16 against 500M at 8, r2 is 500M at 32 against 1B at 16. Elo for A and a
95% interval clustered by position, as in results/39-49.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze_search_data_match import clustered  # noqa: E402

PAIRS = {"r1": ("50_match_r1_225M_sims16_vs_500M_sims8.json", "225M", 16, "500M", 8),
         "r2": ("50_match_r2_500M_sims32_vs_1B_sims16.json", "500M", 32, "1B", 16)}
RULE = {"contains": "one doubling of simulations buys one doubling of data here too",
        "against": "here a doubling of simulations buys less than the doubling of data",
        "for": "here a doubling of simulations buys more than the doubling of data"}


def main() -> None:
    out = {}
    for name, (f, a, a_sims, b, b_sims) in PAIRS.items():
        d = json.loads((HERE / f).read_text())
        assert d["a_sims"] == a_sims and d["b_sims"] == b_sims
        s = clustered(d["results"])
        side = ("contains" if s["elo_low"] <= 0 <= s["elo_high"]
                else "for" if s["elo_low"] > 0 else "against")
        out[name] = {"a": f"{a} at {a_sims} simulations", "b": f"{b} at {b_sims} simulations",
                     "file": f, **s, "interval": side, "verdict": RULE[side],
                     "a_seconds_per_move": round(d["a_time"]["mean_s"], 4),
                     "b_seconds_per_move": round(d["b_time"]["mean_s"], 4),
                     "a_network_calls_per_move": round(d["a_time"]["network_calls_mean"], 1),
                     "b_network_calls_per_move": round(d["b_time"]["network_calls_mean"], 1),
                     "gpu_seconds": d["seconds"]}
    both = all(p["interval"] == "contains" for p in out.values())
    out["range"] = ("the one-for-one exchange of results/49 holds from 225M to 1B examples "
                    "and from 8 to 32 simulations" if both else
                    "the one-for-one exchange of results/49 does not hold over the range")
    print(json.dumps(out, indent=1))
    (HERE / "50_search_both_range_analysis.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
