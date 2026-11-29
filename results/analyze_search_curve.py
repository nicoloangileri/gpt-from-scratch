"""The analysis fixed in kaggle_chess/build_search_curve.py, applied to results/47.

    python results/analyze_search_curve.py    # writes results/47_search_curve_analysis.json

95% intervals: Wilson for one accuracy, normal on the per-puzzle differences for
anything paired (every job ran the same 2,000 puzzles in the same order).
"""
import json, math
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
M = ["100M", "225M", "500M", "1B"]
S = [0, 4, 8, 16, 32, 64, 128, 256]
R = {m: {s: np.array(json.loads((HERE / f"47_curve_{m}_sims{s}.json").read_text())["rows"]) for s in S} for m in M}
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n; c = (p + z*z/(2*n)) / d; h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return c - h, c + h
def paired(a, b):
    d = a.astype(float) - b; return d.mean(), 1.96 * d.std(ddof=1) / math.sqrt(len(d))
out = {"curve": {}, "exchange": {}, "convergence": {}, "search_gain": {}}
for m in M:
    out["curve"][m] = {}
    for s in S:
        k, n = int(R[m][s].sum()), len(R[m][s]); lo, hi = wilson(k, n)
        out["curve"][m][s] = {"solved": k, "n": n, "acc": k/n, "ci95": [lo, hi]}
    g, h = paired(R[m][256], R[m][0]); out["search_gain"][m] = {"gain_256_vs_0": g, "ci95_half": h}
for small, big in zip(M, M[1:]):
    target = R[big][0].mean(); acc = [R[small][s].mean() for s in S]; res = None
    for i in range(len(S) - 1):
        if acc[i] < target <= acc[i+1]:
            x0 = 0 if S[i] == 0 else math.log2(S[i]); x1 = math.log2(S[i+1])
            # none of the targets falls between 0 and 4 simulations, where log2 is undefined
            x = x0 + (target - acc[i]) / (acc[i+1] - acc[i]) * (x1 - x0)
            res = 2 ** x; break
    gap0 = paired(R[big][0], R[small][0])
    best = paired(R[small][256], R[big][0])
    out["exchange"][f"{small}->{big}"] = {"target_bare_big": target, "sims_needed": res,
        "bare_gap": gap0, "small256_minus_bigbare": best}
for s in [0, 256]:
    out["convergence"][s] = paired(R["1B"][s], R["100M"][s])
dd = (R["1B"][256].astype(float) - R["100M"][256]) - (R["1B"][0].astype(float) - R["100M"][0])
out["convergence"]["change"] = (dd.mean(), 1.96 * dd.std(ddof=1) / math.sqrt(len(dd)))
for m in M:
    print(m, " ".join(f"{s}:{out['curve'][m][s]['acc']:.4f}" for s in S),
          f"| gain256 {out['search_gain'][m]['gain_256_vs_0']*100:+.2f} +-{out['search_gain'][m]['ci95_half']*100:.2f} pp")
for k, v in out["exchange"].items():
    print(k, f"target {v['target_bare_big']:.4f} sims {v['sims_needed']}", f"bare gap {v['bare_gap'][0]*100:.2f}+-{v['bare_gap'][1]*100:.2f}",
          f"small@256 - big@0 {v['small256_minus_bigbare'][0]*100:+.2f}+-{v['small256_minus_bigbare'][1]*100:.2f}")
for k, v in out["convergence"].items():
    print("conv", k, f"{v[0]*100:.2f} +- {v[1]*100:.2f} pp")
json.dump(out, open(HERE / "47_search_curve_analysis.json", "w"), indent=1, default=float)
