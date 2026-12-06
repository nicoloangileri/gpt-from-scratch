"""results/49: the two matches of kaggle_chess/build_search_both_match.py, with the rule
fixed in that builder before the games.

    python results/analyze_search_both_match.py

The 500M model with 16 or 32 simulations (A) against the 1B model with 8 (B). Elo for A
and a 95% interval clustered by position, as in results/39-48.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze_search_data_match import clustered  # noqa: E402

PAIRS = {"q1": ("49_match_q1_500M_sims16_vs_1B_sims8.json", 16, 2),
         "q2": ("49_match_q2_500M_sims32_vs_1B_sims8.json", 32, 4)}
RULE = {"contains": "at this ratio of simulations, search buys the doubling of data",
        "against": "this many simulations do not buy the doubling of data",
        "for": "this many simulations buy more than the doubling of data"}


def main() -> None:
    out = {}
    for name, (f, sims, ratio) in PAIRS.items():
        d = json.loads((HERE / f).read_text())
        assert d["a_sims"] == sims and d["b_sims"] == 8
        s = clustered(d["results"])
        side = ("contains" if s["elo_low"] <= 0 <= s["elo_high"]
                else "for" if s["elo_low"] > 0 else "against")
        out[name] = {"a": f"500M at {sims} simulations", "b": "1B at 8 simulations",
                     "ratio": ratio, "file": f, **s, "interval": side, "verdict": RULE[side],
                     "a_seconds_per_move": round(d["a_time"]["mean_s"], 4),
                     "b_seconds_per_move": round(d["b_time"]["mean_s"], 4),
                     "a_network_calls_per_move": round(d["a_time"]["network_calls_mean"], 1),
                     "b_network_calls_per_move": round(d["b_time"]["network_calls_mean"], 1),
                     "gpu_seconds": d["seconds"]}
    ok = [p["ratio"] for p in out.values() if p["interval"] != "against"]
    out["exchange_rate"] = (f"{min(ok)}x the simulations buy a doubling of data" if ok
                            else "above 4x the simulations")
    print(json.dumps(out, indent=1))
    (HERE / "49_search_both_match_analysis.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
