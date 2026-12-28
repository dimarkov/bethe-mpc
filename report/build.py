"""Fill the report template with tables and charts from results/*.json.

Writes report/index.html (a standalone page) and, with --fragment PATH, the bare page content that the
published artifact is built from.
"""

import argparse
import json
import re
import subprocess
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHELL_HEAD = (
    '<!doctype html><html lang="en"><head><meta charset="utf-8">'
    '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">'
    "<style>body{margin:0}img{max-width:100%}[hidden]{display:none!important}</style></head><body>\n"
)
SHELL_TAIL = "\n</body></html>\n"

AGENT_NAMES = {
    "bethe_averaged": "Open-loop Bethe agent, averaged selection",
    "bethe_maximum": "Open-loop Bethe agent, maximum selection",
    "open_loop": "Open loop, expected cost",
    "qmdp": "State-level backward message (QMDP)",
    "lookahead_1": "Closed loop, depth 1",
    "lookahead_2": "Closed loop, depth 2",
    "lookahead_3": "Closed loop, depth 3",
    "lookahead_4": "Closed loop, depth 4",
    "point_based": "Closed loop, point-based leaves",
    "closed_loop_exact": "Closed loop, full depth",
}


def num(x, digits=2, signed=False):
    """A number with a typographic minus sign."""
    text = f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}"
    if float(text) == 0:
        text = f"{0:.{digits}f}"
    return text.replace("-", "−")


def pct(x, digits=1):
    return f"{100 * x:.{digits}f}%"


def count(n):
    return f"{n:,}"


def load(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def test_count():
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q"], cwd=ROOT, capture_output=True,
                         text=True, check=True).stdout
    return re.search(r"(\d+) tests? collected", out).group(1)


# --- T-maze ----------------------------------------------------------------------------------------------------

def tmaze_rows(tmaze):
    rows = []
    for name, r in tmaze["agents"].items():
        values = ", ".join(num(v) for v in r["first_decision_values"])
        if name == "bethe_averaged":
            values = "probabilities " + values
        rows.append(
            f'    <tr><th>{AGENT_NAMES[name]}</th><td class="num">{pct(r["cue_first"]["mean"])}</td>'
            f'<td class="num">{pct(r["success"]["mean"])}</td>'
            f'<td class="num">{num(r["mean_return"], signed=True)}</td><td>{values}</td></tr>')
    return "\n".join(rows)


def diverging(value, scale=1.0):
    pole = "var(--div-pos)" if value > 0 else "var(--div-neg)"
    return f"color-mix(in oklab, {pole} {round(100 * min(1.0, abs(value) / scale))}%, var(--div-mid))"


def phase_svg(phase):
    rewards, costs, adv = phase["rewards"], phase["move_costs"], phase["advantage"]
    rows, cols = range(0, len(rewards), 2), range(0, len(costs), 2)
    n_r, n_c = len(rows), len(cols)
    width, height, left, right, top, bottom = 560, 430, 58, 14, 12, 50
    pw, ph = (width - left - right) / n_c, (height - top - bottom) / n_r

    def x_of(j):  # centre of column j
        return left + (j + 0.5) * pw

    def y_of(i):  # centre of row i, reward increasing upwards
        return top + (n_r - 1 - i + 0.5) * ph

    out = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Heat map of the advantage of reading the cue '
           f'first, by reward and move cost. The advantage is positive above the line reward = 2 x move cost.">']
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            v = adv[r][c]
            verdict = ("No difference" if abs(v) < 1e-9 else
                       f"Cue first is {'better' if v > 0 else 'worse'} by {abs(v):.2f} nats")
            tip = f"{verdict}|reward {rewards[r]:.2f}, move cost {costs[c]:.3f}"
            out.append(f'<rect class="cell" x="{x_of(j) - pw / 2 + 1:.1f}" y="{y_of(i) - ph / 2 + 1:.1f}" '
                       f'width="{pw - 2:.1f}" height="{ph - 2:.1f}" style="fill:{diverging(v)}" '
                       f'data-tip="{escape(tip)}"/>')
    out.append(f'<line class="boundary" x1="{x_of(0):.1f}" y1="{y_of(0):.1f}" x2="{x_of(n_c - 1):.1f}" '
               f'y2="{y_of(n_r - 1):.1f}"/>')
    for j in range(0, n_c, 4):
        out.append(f'<text class="axis" x="{x_of(j):.1f}" y="{height - bottom + 16}" text-anchor="middle">'
                   f'{costs[cols[j]]:.1f}</text>')
    for i in range(0, n_r, 4):
        out.append(f'<text class="axis" x="{left - 8}" y="{y_of(i) + 4:.1f}" text-anchor="end">'
                   f'{rewards[rows[i]]:.1f}</text>')
    out.append(f'<text class="title" x="{left + (width - left - right) / 2:.1f}" y="{height - 10}" '
               f'text-anchor="middle">Move cost (nats)</text>')
    out.append(f'<text class="title" transform="translate(14 {top + (height - top - bottom) / 2:.1f}) rotate(-90)" '
               f'text-anchor="middle">Reward (nats)</text>')
    out.append(f'<text class="mark" x="{x_of(2):.1f}" y="{y_of(n_r - 4):.1f}">reads the cue first</text>')
    out.append(f'<text class="mark" x="{x_of(n_c - 3):.1f}" y="{y_of(3):.1f}" text-anchor="end">does not go</text>')
    out.append("</svg>")
    return "".join(out)


def phase_ramp():
    return "".join(f'<span style="background:{diverging(v)}"></span>' for v in (-1, -0.67, -0.33, 0, 0.33, 0.67, 1))


def phase_table(phase):
    rewards, costs, adv = phase["rewards"], phase["move_costs"], phase["advantage"]
    cols = range(0, len(costs), 4)
    head = "".join(f'<th class="num">{costs[c]:.2f}</th>' for c in cols)
    body = []
    for r in reversed(range(0, len(rewards), 4)):
        cells = "".join(f'<td class="num">{num(adv[r][c], signed=True)}</td>' for c in cols)
        body.append(f"<tr><th>{rewards[r]:.1f}</th>{cells}</tr>")
    return (f"<thead><tr><th>Reward \\ move cost</th>{head}</tr></thead><tbody>" + "".join(body) + "</tbody>")


def stopping_table(stopping):
    costs = stopping["sample_costs"]
    head = "".join(f"<th>{c:g}</th>" for c in costs)
    body = []
    for reward, rows in stopping["by_reward"].items():
        cells = []
        for row in rows:
            mean, hist = row["mean_readings"], row["readings_histogram"]
            level = 1 if mean < 2 else 2 if mean < 3.4 else 3 if mean < 4.2 else 4
            total = sum(hist)
            spread = ", ".join(f"{n} in {round(100 * h / total)}%" for n, h in enumerate(hist) if h)
            tip = (f"{mean:.2f} readings on average|reward {float(reward):g}, price {row['sample_cost']:g}|"
                   f"readings: {spread}|correct arm in {pct(row['success']['mean'])}")
            cells.append(f'<td><span class="lv{level}" tabindex="0" data-tip="{escape(tip)}">{mean:.2f}</span></td>')
        body.append(f"    <tr><th>{float(reward):g}</th>{''.join(cells)}</tr>")
    return (f'    <thead><tr><th rowspan="2">Reward (nats)</th><th colspan="{len(costs)}">Price of one more reading '
            f"(nats)</th></tr><tr>{head}</tr></thead>\n    <tbody>\n" + "\n".join(body) + "\n    </tbody>")


def stopping_example(stopping):
    rows = {row["sample_cost"]: row for row in stopping["by_reward"]["1.0"]}
    hist = rows[0.05]["readings_histogram"]
    validity = stopping["validity"]
    agree = validity ** 2 + (1 - validity) ** 2
    return (f"At reward 1 and a price of 0.05, for example, it reads until one answer leads by two. Two readings "
            f"suffice in {round(100 * hist[2] / sum(hist))}% of episodes, which is how often the first two agree "
            f"({pct(agree)} in expectation), and the rest read on while time allows. At a price of 0.2 it takes a "
            f"single reading and commits.")


def habit_rows(habits):
    variants = habits["variants"]
    rows = []
    for i, beta in enumerate(habits["betas"]):
        cells = "".join(
            f'<td class="num">{pct(variants[name][i]["cue_first"]["mean"])}</td>'
            f'<td class="num">{num(variants[name][i]["mean_return"], signed=True)}</td>'
            for name in ("soft_uniform", "soft_sticky", "hard_sticky"))
        rows.append(f"    <tr><th>{beta:g}</th>{cells}</tr>")
    return "\n".join(rows)


def habit_threshold(habits):
    """Beta above which the deterministic agent prefers cue-then-arm (one switch) to repeating 'stay'."""
    import math
    stay = habits["stay_probability"]
    other = (1.0 - stay) / 3
    worth = habits["reward"] - 2 * habits["move_cost"]
    return f"\\(\\ln({stay:g}/{other:g})/{worth:g}\\approx{math.log(stay / other) / worth:.1f}\\)"


# --- grid world ------------------------------------------------------------------------------------------------

def check_grid_claims(grid):
    """The report says closed-loop equals full information and east ties with north; refuse to say it if not."""
    up, east = 0, 3
    for first in grid["first_decision"]:
        closed, informed = first["closed_loop"], first["full_information"]
        assert abs(min(closed) - min(informed)) < 1e-9, first
        assert abs(closed[up] - closed[east]) < 1e-9, first


def grid_rows(grid):
    fixed, drawn = grid["settings"]["fixed_start"], grid["settings"]["start_from_prior"]
    rows = []
    for name in fixed:
        cells = "".join(
            f'<td class="num">{pct(s[name]["success"]["mean"])} ± {pct(s[name]["success"]["se"])}</td>'
            f'<td class="num">{pct(s[name]["east_first"]["mean"], 0)}</td>' for s in (fixed, drawn))
        rows.append(f"    <tr><th>{AGENT_NAMES[name]}</th>{cells}</tr>")
    return "\n".join(rows)


def grid_panel(result, title, n=4):
    cell, margin = 64, 6
    size = n * cell + 2 * margin
    accuracy = {0: 0.5, 1: 0.5, 2: 2 / 3, 3: 1.0}
    episodes = sum(result["first_action"])

    def centre(state):
        x, y = state % n, state // n
        return margin + (x + 0.5) * cell, margin + (n - 1 - y + 0.5) * cell

    out = [f'<svg viewBox="0 0 {size} {size}" role="img" aria-label="{escape(title)}: share of episodes using each '
           f'step between neighbouring cells.">']
    for s in range(n * n):
        cx, cy = centre(s)
        out.append(f'<rect class="room" x="{cx - cell / 2 + 1:.0f}" y="{cy - cell / 2 + 1:.0f}" width="{cell - 2}" '
                   f'height="{cell - 2}"/>')
        out.append(f'<circle class="fog" cx="{cx:.0f}" cy="{cy:.0f}" r="{3 + 36 * (1 - accuracy[s % n]):.0f}"/>')
    used = [[a + b for a, b in zip(ra, rb)] for ra, rb in zip(result["edges_succeeded"], result["edges_failed"])]
    for s in range(n * n):
        for t in range(s + 1, n * n):
            share = (used[s][t] + used[t][s]) / episodes
            if share < 0.002:
                continue
            (x1, y1), (x2, y2) = centre(s), centre(t)
            line = f'x1="{x1:.0f}" y1="{y1:.0f}" x2="{x2:.0f}" y2="{y2:.0f}"'
            tip = f"{pct(share)} of episodes|between ({s % n},{s // n}) and ({t % n},{t // n})"
            out.append(f'<g data-tip="{escape(tip)}"><line class="hit" {line}/>'
                       f'<line class="flow" {line} stroke-width="{1.5 + 12 * share:.1f}"/></g>')
    for label, state in (("start", 1), ("goal", n * (n - 2) + n - 1)):
        cx, cy = centre(state)
        out.append(f'<rect class="place" x="{cx - cell / 2 + 2:.0f}" y="{cy - cell / 2 + 2:.0f}" width="{cell - 4}" '
                   f'height="{cell - 4}"/>')
        out.append(f'<text class="mark" x="{cx:.0f}" y="{cy - cell / 2 + 16:.0f}" text-anchor="middle">{label}</text>')
    out.append("</svg>")
    note = (f'east first {pct(result["east_first"]["mean"], 0)}, goal reached {pct(result["success"]["mean"])}')
    return f'<div class="panel"><h4>{escape(title)}<span>{note}</span></h4>{"".join(out)}</div>'


def grid_edge_table(results, names, n=4):
    """The path diagram as numbers: share of episodes using each step, for steps used in at least 1%."""
    shares = []
    for name in names:
        r = results[name]
        episodes = sum(r["first_action"])
        used = [[a + b for a, b in zip(ra, rb)] for ra, rb in zip(r["edges_succeeded"], r["edges_failed"])]
        shares.append({(s, t): (used[s][t] + used[t][s]) / episodes
                       for s in range(n * n) for t in range(s + 1, n * n)})
    steps = [k for k in shares[0] if max(sh[k] for sh in shares) >= 0.01]
    head = "".join(f'<th class="num">{AGENT_NAMES[name]}</th>' for name in names)
    body = "".join(
        f"<tr><th>({s % n},{s // n}) \u2013 ({t % n},{t // n})</th>"
        + "".join(f'<td class="num">{pct(sh[(s, t)])}</td>' for sh in shares) + "</tr>" for s, t in steps)
    return f"<thead><tr><th>Step between cells</th>{head}</tr></thead><tbody>{body}</tbody>"


# --- solvers ---------------------------------------------------------------------------------------------------

def solver_tables(solvers):
    rows = solvers["by_distance"]
    head = "".join(f'<th class="num">Distance {d}<br>{r["horizon"]} actions</th>' for d, r in rows.items())
    cost = ['    <tr><th>Optimum (full tree)</th>'
            + "".join(f'<td class="num">{num(r["exact_value"])}</td>' for r in rows.values()) + "</tr>"]
    names = list(next(iter(rows.values()))["solvers"])
    for name in names:
        cells = []
        for r in rows.values():
            s = r["solvers"][name]
            stays = s["reached_cue"]["mean"] == 0
            cells.append(f'<td class="num{" dim" if stays else ""}">{num(s["mean_cost"])}</td>')
        cost.append(f"    <tr><th>{AGENT_NAMES[name]}</th>{''.join(cells)}</tr>")

    def span(values, unit, digits):
        lo, hi = min(values), max(values)
        return f"{lo:.{digits}f} {unit}" if round(lo, digits) == round(hi, digits) else f"{lo:.{digits}f} to {hi:.{digits}f} {unit}"

    times = []
    for name in names:
        ms = [r["solvers"][name]["decision_ms"] for r in rows.values()]
        if name == "point_based":
            offline = [r["point_based_offline_seconds"] for r in rows.values()]
            before = span(offline, "s", 0) + ", four rounds of 512 simulated episodes"
        else:
            before = "one backward pass"
        times.append(f'    <tr><th>{AGENT_NAMES[name]}</th><td class="num">{span(ms, "ms", 3)}</td><td>{before}</td></tr>')
    exact = [r["exact_seconds_including_compile"] for r in rows.values()]
    horizons = [r["horizon"] for r in rows.values()]
    times.append(f'    <tr><th>Full tree</th><td class="num">{exact[0]:.1f} s at {horizons[0]} actions, '
                 f'{exact[-1]:.0f} s at {horizons[-1]}</td><td>one backward pass</td></tr>')

    short = [d for d, r in rows.items()
             if r["point_based_by_rounds"]["2"]["upper_bound"] - r["exact_value"] > 0.01]
    met = all(abs(r["point_based_by_rounds"]["4"]["upper_bound"] - r["exact_value"]) < 1e-3 for r in rows.values())
    note = []
    if short:
        d = short[-1]
        r = rows[d]
        note.append(f'after two rounds of belief collection its bound at distance {d} was '
                    f'{num(r["point_based_by_rounds"]["2"]["upper_bound"])} against an optimum of '
                    f'{num(r["exact_value"])}, because too few simulated episodes had read the cue more than once')
    note.append("after four rounds its bound equals the optimum at every distance" if met
                else "after four rounds its bound still misses the optimum at some distances")
    return head, "\n".join(cost), "\n".join(times), (", and ".join(note) + ".")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fragment", type=Path, help="also write the bare page content to this path")
    args = parser.parse_args()

    tmaze, grid, solvers, habits = load("tmaze"), load("grid"), load("solvers"), load("habits")
    check_grid_claims(grid)
    fixed = grid["settings"]["fixed_start"]
    head, cost_rows, time_rows, rounds_note = solver_tables(solvers)
    stopping = tmaze["stopping"]
    fill = {
        "TEST_COUNT": test_count(),
        "TMAZE_CLOSED_RETURN": num(tmaze["agents"]["closed_loop_exact"]["mean_return"], signed=True),
        "TMAZE_EPISODES": count(sum(tmaze["agents"]["closed_loop_exact"]["first_action"])),
        "TMAZE_ROWS": tmaze_rows(tmaze),
        "OL_CUE": num(tmaze["agents"]["bethe_maximum"]["first_decision_values"][3]),
        "OL_ARM": num(tmaze["agents"]["bethe_maximum"]["first_decision_values"][1]),
        "CL_CUE": num(tmaze["agents"]["closed_loop_exact"]["first_decision_values"][3]),
        "HABIT_STAY": f'{habits["stay_probability"]:g}',
        "HABIT_EPISODES": count(habits["episodes"]),
        "HABIT_ROWS": habit_rows(habits),
        "HABIT_THRESHOLD": habit_threshold(habits),
        "PHASE_CELLS": count(len(tmaze["phase"]["rewards"]) * len(tmaze["phase"]["move_costs"])),
        "PHASE_SVG": phase_svg(tmaze["phase"]),
        "PHASE_RAMP": phase_ramp(),
        "PHASE_TABLE": phase_table(tmaze["phase"]),
        "STOP_VALIDITY": f'{stopping["validity"]:g}',
        "STOP_HORIZON": str(stopping["horizon"]),
        "STOP_EPISODES": count(sum(stopping["by_reward"]["1.0"][0]["readings_histogram"])),
        "STOP_TABLE": stopping_table(stopping),
        "STOP_EXAMPLE": stopping_example(stopping),
        "GRID_FIRST_OBS": str(len(grid["first_decision"])),
        "GRID_ROWS": grid_rows(grid),
        "GRID_PANELS": grid_panel(fixed["bethe_averaged"], AGENT_NAMES["bethe_averaged"])
        + grid_panel(fixed["closed_loop_exact"], AGENT_NAMES["closed_loop_exact"]),
        "GRID_EDGE_TABLE": grid_edge_table(fixed, ("bethe_averaged", "closed_loop_exact")),
        "GRID_VOI": num(grid["value_of_feedback_nats"]),
        "SOLVER_REWARD": f'{solvers["reward"]:g}',
        "SOLVER_VALIDITY": f'{solvers["validity"]:g}',
        "SOLVER_SAMPLE": f'{solvers["sample_cost"]:g}',
        "SOLVER_EPISODES": count(solvers["episodes"]),
        "SOLVER_HEAD": head,
        "SOLVER_COST_ROWS": cost_rows,
        "SOLVER_TIME_ROWS": time_rows,
        "SOLVER_ROUNDS_NOTE": rounds_note,
    }
    page = (ROOT / "report" / "template.html").read_text()
    for key, value in fill.items():
        assert "{{" + key + "}}" in page, key
        page = page.replace("{{" + key + "}}", value)
    left = re.findall(r"\{\{\w+\}\}", page)
    assert not left, left

    (ROOT / "report" / "index.html").write_text(SHELL_HEAD + page + SHELL_TAIL)
    print("wrote", ROOT / "report" / "index.html")
    if args.fragment:
        args.fragment.write_text(page)
        print("wrote", args.fragment)


if __name__ == "__main__":
    main()
