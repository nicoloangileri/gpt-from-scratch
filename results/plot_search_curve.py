"""Draw the search curve of results/47: puzzles solved against simulations per move.

    python results/plot_search_curve.py   # writes results/search_curve_light.svg, _dark.svg

Same conventions as plot_curve.py: plain SVG, one file per theme. The four lines are the
same 15M-parameter model after four amounts of training, an ordered quantity, so they
share one hue from light (least data) to dark (most) in light mode, and the reverse in
dark mode, instead of four categorical colours; each line is also named at its end.
Every number is read from the results/47 files, not typed in.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = ["100M", "225M", "500M", "1B"]
SIMS = [0, 4, 8, 16, 32, 64, 128, 256]

THEMES = {   # blue ramp steps 250/350/450/600 of the dataviz reference palette
    "light": dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", muted="#898781",
                  grid="#e1e0d9", axis="#c3c2b7",
                  ramp=["#86b6ef", "#5598e7", "#2a78d6", "#184f95"]),
    "dark": dict(surface="#1a1a19", ink="#ffffff", ink2="#c3c2b7", muted="#898781",
                 grid="#2c2c2a", axis="#383835",
                 ramp=["#184f95", "#2a78d6", "#5598e7", "#86b6ef"]),
}

W, H = 920, 460
LEFT, RIGHT, TOP, BOTTOM = 64, 670, 78, 392
Y_MIN, Y_MAX = 45, 80
FONT = "font-family='-apple-system, Segoe UI, Helvetica, Arial, sans-serif'"


def load() -> dict:
    return {m: {s: json.loads((HERE / f"47_curve_{m}_sims{s}.json").read_text())["accuracy"] * 100
                for s in SIMS} for m in MODELS}


def x(i: int) -> float:                 # budgets are evenly spaced: each step doubles
    return LEFT + i / (len(SIMS) - 1) * (RIGHT - LEFT)


def y(pct: float) -> float:
    return BOTTOM - (pct - Y_MIN) / (Y_MAX - Y_MIN) * (BOTTOM - TOP)


def text(px, py, s, colour, size=12, anchor="start", weight="normal") -> str:
    return (f"<text x='{px:.1f}' y='{py:.1f}' fill='{colour}' font-size='{size}' "
            f"text-anchor='{anchor}' font-weight='{weight}' {FONT}>{s}</text>")


def draw(theme: str, acc: dict) -> str:
    c = THEMES[theme]
    out = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' width='{W}' "
           f"height='{H}' role='img' aria-labelledby='t d'>",
           "<title id='t'>Puzzles solved against search simulations, four amounts of training</title>",
           "<desc id='d'>" + "; ".join(
               f"{m} examples: " + ", ".join(f"{s} sims {acc[m][s]:.1f}%" for s in SIMS)
               for m in MODELS) + ".</desc>",
           f"<rect width='{W}' height='{H}' fill='{c['surface']}'/>",
           text(LEFT, 30, "Search adds the same to every model: the curves run parallel",
                c["ink"], 16, weight="600"),
           text(LEFT, 50, "15M-parameter model after 100M to 1B training examples, MCTS at "
                "play time, first 2,000 test puzzles (95% interval about ±2 points)",
                c["ink2"], 12)]
    for pct in range(Y_MIN, Y_MAX + 1, 5):
        out.append(f"<line x1='{LEFT}' x2='{RIGHT}' y1='{y(pct):.1f}' y2='{y(pct):.1f}' "
                   f"stroke='{c['grid'] if pct != Y_MIN else c['axis']}' stroke-width='1'/>")
        out.append(text(LEFT - 8, y(pct) + 4, f"{pct}%", c["muted"], 11, "end"))
    for i, s in enumerate(SIMS):
        out.append(text(x(i), BOTTOM + 18, "none" if s == 0 else str(s), c["muted"], 11, "middle"))
    out.append(text((LEFT + RIGHT) / 2, BOTTOM + 40,
                    "simulations per move (each step doubles; none = the network alone)",
                    c["ink2"], 12, "middle"))
    # where the 1B model starts with no search, and the smaller models with search cross it
    bare = acc["1B"][0]
    out.append(f"<line x1='{LEFT}' x2='{RIGHT}' y1='{y(bare):.1f}' y2='{y(bare):.1f}' "
               f"stroke='{c['muted']}' stroke-width='1' stroke-dasharray='4 4'/>")
    out.append(text(RIGHT - 4, y(bare) - 7, f"1B with no search: {bare:.1f}%",
                    c["ink2"], 11, "end"))
    for m, colour in zip(MODELS, c["ramp"]):
        pts = " ".join(f"{x(i):.1f},{y(acc[m][s]):.1f}" for i, s in enumerate(SIMS))
        out.append(f"<polyline points='{pts}' fill='none' stroke='{colour}' stroke-width='2' "
                   "stroke-linejoin='round' stroke-linecap='round'/>")
        for i, s in enumerate(SIMS):
            out.append(f"<circle cx='{x(i):.1f}' cy='{y(acc[m][s]):.1f}' r='5' fill='{colour}' "
                       f"stroke='{c['surface']}' stroke-width='2'><title>{m} examples, "
                       f"{s} simulations: {acc[m][s]:.1f}%</title></circle>")
        out.append(text(RIGHT + 12, y(acc[m][256]) + 4, f"{m} examples", c["ink"], 12, weight="600"))
        out.append(text(RIGHT + 112, y(acc[m][256]) + 4,
                        f"{acc[m][0]:.1f} → {acc[m][256]:.1f}%", c["ink2"], 12))
    out.append("</svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    acc = load()
    for theme in THEMES:
        path = HERE / f"search_curve_{theme}.svg"
        path.write_text(draw(theme, acc))
        print("wrote", path)
