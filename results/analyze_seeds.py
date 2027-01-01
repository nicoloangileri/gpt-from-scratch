"""results/54: the 100M and 225M models trained three times each, read with the rule that
kaggle_chess/build_seeds.py fixed before the runs.

    python results/analyze_seeds.py

Points as in the builder: 1 puzzles without search, 2 search on puzzles, 3 games with
search on both sides, 4 games between the three 225M models. Seed 1337 is the first run
(results/17 and 47); seeds 1 and 2 are the new ones.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze_search_data_match import clustered  # noqa: E402

FIRST, NEW = 1337, (1, 2)
SIZES, SIMS = ("100M", "225M"), (0, 8, 64)
T4DF = 2.776                                    # 97.5% point of a t with 4 degrees of freedom
GAPS = {"100M to 225M": 11.2, "225M to 500M": 4.5, "500M to 1B": 3.2}    # the README's curve


def mean(x):
    return sum(x) / len(x)


def sd(x):
    return math.sqrt(sum((v - mean(x)) ** 2 for v in x) / (len(x) - 1))


def pooled(groups):
    """The common deviation of groups of equal size."""
    return math.sqrt(mean([sd(g) ** 2 for g in groups]))


def bare_puzzles(solved: dict) -> dict:
    """Point 1. `solved`: {size: {seed: percent of the 10,000}}."""
    runs = {size: list(by_seed.values()) for size, by_seed in solved.items()}
    s = pooled(list(runs.values()))
    limit = T4DF * s * math.sqrt(2)
    return {"runs": solved,
            "mean": {k: round(mean(v), 2) for k, v in runs.items()},
            "sd": {k: round(sd(v), 2) for k, v in runs.items()},
            "pooled_sd": round(s, 2), "limit_between_two_single_runs": round(limit, 2),
            "gaps": {k: {"points": g, "told_apart": g > limit} for k, g in GAPS.items()}}


def search_gain(acc: dict) -> dict:
    """Point 2. `acc`: {size: {seed: {sims: percent of the 2,000}}}."""
    top = max(SIMS)
    gain = {size: {seed: a[top] - a[0] for seed, a in by_seed.items()} for size, by_seed in acc.items()}
    small, large = (list(gain[size].values()) for size in SIZES)
    diff = mean(small) - mean(large)
    half = T4DF * pooled([small, large]) * math.sqrt(1 / len(small) + 1 / len(large))
    below = {seed: acc["100M"][seed][top] < acc["225M"][seed][0] for seed in acc["100M"]}
    return {"accuracy": acc,
            "gain": {k: {s: round(v, 2) for s, v in g.items()} for k, g in gain.items()},
            "difference_of_mean_gains": [round(v, 2) for v in (diff, diff - half, diff + half)],
            "search_adds_the_same": abs(diff) < 2 and diff - half <= 0 <= diff + half,
            "small_with_search_below_large_without": below,
            "search_does_not_close_the_gap": all(below.values())}


def both_search(results: dict) -> dict:
    """Point 3. `results`: {seed: list of games from the 100M model's side}."""
    games = {seed: clustered(r) for seed, r in results.items()}
    return {"games": games,
            "data_worth_more_than_search": all(g["elo_high"] < 0 for g in games.values())}


def load(name: str):
    return json.loads((HERE / name).read_text())


def parts(pattern: str) -> list[float]:
    """The games of every part of a match that was played, in order."""
    files = sorted(HERE.glob(pattern), key=lambda p: int(p.stem.rsplit("part", 1)[1]))
    return [g for f in files for g in json.loads(f.read_text())["results"]]


def main() -> None:
    first = load("17_eval_on_kaggle.json")
    solved = {size: {FIRST: first[f"chess_{size}.pt"]["puzzles"]["solved"] / 100} for size in SIZES}
    acc = {size: {FIRST: {}} for size in SIZES}
    for size in SIZES:
        for seed in NEW:
            d = load(f"54_puzzles_{size}_seed{seed}.json")
            assert d["attempted"] == 10_000, (size, seed)
            solved[size][seed] = d["solved"] / 100
        for seed in (FIRST, *NEW):
            for sims in SIMS:
                d = load(f"47_curve_{size}_sims{sims}.json" if seed == FIRST
                         else f"54_curve_{size}_seed{seed}_sims{sims}.json")
                assert d["attempted"] == 2_000 and d["sims"] == sims, (size, seed, sims)
                acc[size].setdefault(seed, {})[sims] = d["solved"] / 20
    runs = (FIRST, *NEW)
    out = {"1_puzzles": bare_puzzles(solved), "2_search": search_gain(acc),
           "3_both_search": both_search({
               s: parts(f"54_match_seed{s}_100M_sims16_vs_225M_sims8_part*.json") for s in runs}),
           "4_between_225M_runs": {
               f"{a} against {b}": clustered(parts(f"54_match_225M_seed{a}_vs_seed{b}_part*.json"))
               for i, a in enumerate(runs) for b in runs[i + 1:]}}
    print(json.dumps(out, indent=1))
    (HERE / "54_seeds_analysis.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
