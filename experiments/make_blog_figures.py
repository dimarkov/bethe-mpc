"""Generate the 8 vector SVG figures for the 4-part Active Inference as MPC blog series.

All figures use:
  - Explicit opaque Gruvbox dark backgrounds (#282828 panel card, #1d2021 plot canvas) audited for WCAG 2.2 AA
    contrast via palette_audit.py (#ebdbb2 text 10.75:1, #a89984 axis labels 5.30:1, series >= 4.29:1).
  - Redundant non-color encodings: line dash styles, distinct vector marker glyphs (circle, square, triangle,
    diamond), shaded uncertainty bands, and direct labels.
  - Real simulation outputs from results/{grid,tmaze,habits,solvers,bandits_blog}.json.

Writes SVGs to /home/dima/projects/dimarkov.github.io/img/blog/actinf-mpc/ and a provenance manifest to
results/blog_figures_manifest.json.
"""

from __future__ import annotations

import json
import math
import re
from html import escape
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT_DIR = RESULTS / "blog_figs"

# WCAG-audited Gruvbox palette against #282828 / #1d2021
BG_CARD = "#282828"
BG_PLOT = "#1d2021"
BG_BOX = "#32302f"
FG = "#ebdbb2"
MUTED = "#a89984"
GRID = "#3c3836"

C_YELLOW = "#fabd2f"   # 8.70:1 on #282828
C_GREEN = "#b8bb26"    # 7.14:1
C_ORANGE = "#fe8019"   # 5.84:1
C_BLUE = "#83a598"     # 5.48:1
C_PURPLE = "#d3869b"   # 5.37:1
C_RED = "#ff6b57"      # >5.2:1 lightened coral
C_AQUA = "#8ec07c"     # >7.4:1

FONT = "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"


def svg_open(w: int, h: int, title: str, desc: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
        f'aria-labelledby="t d" style="font-family:{FONT};background:{BG_CARD}">',
        f"  <title id=\"t\">{escape(title)}</title>",
        f"  <desc id=\"d\">{escape(desc)}</desc>",
        f'  <rect x="0" y="0" width="{w}" height="{h}" fill="{BG_CARD}"/>',
    ]


def svg_text(x: float, y: float, txt: str, size: float = 11.5, fill: str = FG, anchor: str = "start",
             weight: str = "400", rotate: float | None = None) -> str:
    tr = f' transform="rotate({rotate} {x:.1f} {y:.1f})"' if rotate is not None else ""
    return (f'  <text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}"{tr}>{escape(txt)}</text>')


def marker_svg(cx: float, cy: float, kind: str, color: str, r: float = 3.6) -> str:
    if kind == "circle":
        return f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{color}" stroke="{BG_PLOT}" stroke-width="1"/>'
    if kind == "square":
        s = r * 1.75
        return (f'  <rect x="{cx - s/2:.1f}" y="{cy - s/2:.1f}" width="{s:.1f}" height="{s:.1f}" '
                f'fill="{color}" stroke="{BG_PLOT}" stroke-width="1"/>')
    if kind == "triangle":
        p1 = f"{cx:.1f},{cy - r*1.25:.1f}"
        p2 = f"{cx - r*1.15:.1f},{cy + r*0.95:.1f}"
        p3 = f"{cx + r*1.15:.1f},{cy + r*0.95:.1f}"
        return f'  <polygon points="{p1} {p2} {p3}" fill="{color}" stroke="{BG_PLOT}" stroke-width="1"/>'
    if kind == "diamond":
        rr = r * 1.3
        pts = f"{cx:.1f},{cy - rr:.1f} {cx + rr:.1f},{cy:.1f} {cx:.1f},{cy + rr:.1f} {cx - rr:.1f},{cy:.1f}"
        return f'  <polygon points="{pts}" fill="{color}" stroke="{BG_PLOT}" stroke-width="1"/>'
    return ""


class Axes:
    def __init__(self, out: list[str], x0: float, y0: float, w: float, h: float,
                 xlim: tuple[float, float], ylim: tuple[float, float], ylog: bool = False, xlog: bool = False,
                 clip_id: str | None = None):
        self.out = out
        self.x0, self.y0, self.w, self.h = x0, y0, w, h
        self.xlim, self.ylim = xlim, ylim
        self.ylog = ylog
        self.xlog = xlog
        self.clip_id = clip_id
        if clip_id:
            out.append(f'  <defs><clipPath id="{clip_id}"><rect x="{x0:.1f}" y="{y0:.1f}" '
                       f'width="{w:.1f}" height="{h:.1f}"/></clipPath></defs>')
        out.append(f'  <rect x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" height="{h:.1f}" '
                   f'fill="{BG_PLOT}" stroke="{GRID}" stroke-width="1"/>')

    def sx(self, x: float) -> float:
        if self.xlog:
            lx = math.log10(max(x, 1e-12))
            l0, l1 = math.log10(self.xlim[0]), math.log10(self.xlim[1])
            return self.x0 + (lx - l0) / (l1 - l0) * self.w
        return self.x0 + (x - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * self.w

    def sy(self, y: float) -> float:
        if self.ylog:
            ly = math.log10(max(y, 1e-12))
            l0, l1 = math.log10(self.ylim[0]), math.log10(self.ylim[1])
            return self.y0 + self.h - (ly - l0) / (l1 - l0) * self.h
        return self.y0 + self.h - (y - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * self.h

    def grid_and_ticks(self, xticks: list[tuple[float, str]], yticks: list[tuple[float, str]],
                       xlabel: str = "", ylabel: str = "", title: str = "", subtitle: str = ""):
        if title:
            self.out.append(svg_text(self.x0, self.y0 - (22 if subtitle else 10), title, size=12.5, fill=C_YELLOW, weight="700"))
        if subtitle:
            self.out.append(svg_rich(self.x0, self.y0 - 7, subtitle, size=9.8, fill=MUTED))
        for xv, xl in xticks:
            px = self.sx(xv)
            self.out.append(f'  <line x1="{px:.1f}" y1="{self.y0:.1f}" x2="{px:.1f}" y2="{self.y0 + self.h:.1f}" '
                            f'stroke="{GRID}" stroke-width="0.7" stroke-dasharray="2,3"/>')
            self.out.append(svg_rich(px, self.y0 + self.h + 15, xl, size=10.0, fill=MUTED, anchor="middle"))
        for yv, yl in yticks:
            py = self.sy(yv)
            self.out.append(f'  <line x1="{self.x0:.1f}" y1="{py:.1f}" x2="{self.x0 + self.w:.1f}" y2="{py:.1f}" '
                            f'stroke="{GRID}" stroke-width="0.7" stroke-dasharray="2,3"/>')
            self.out.append(svg_text(self.x0 - 7, py + 3.5, yl, size=10.0, fill=MUTED, anchor="end"))
        if xlabel:
            self.out.append(svg_text(self.x0 + self.w / 2, self.y0 + self.h + 33, xlabel, size=11.0, fill=FG, anchor="middle"))
        if ylabel:
            self.out.append(svg_text(self.x0 - 42, self.y0 + self.h / 2, ylabel, size=11.0, fill=FG, anchor="middle", rotate=-90))

    def band(self, xs, y_lo, y_hi, color: str, opacity: float = 0.16):
        pts_top = [f"{self.sx(x):.1f},{self.sy(max(self.ylim[0], min(self.ylim[1], yh))):.1f}" for x, yh in zip(xs, y_hi)]
        pts_bot = [f"{self.sx(x):.1f},{self.sy(max(self.ylim[0], min(self.ylim[1], yl))):.1f}" for x, yl in reversed(list(zip(xs, y_lo)))]
        cp = f' clip-path="url(#{self.clip_id})"' if self.clip_id else ""
        self.out.append(f'  <polygon points="{" ".join(pts_top + pts_bot)}" fill="{color}" fill-opacity="{opacity}"{cp}/>')

    def line(self, xs, ys, color: str, width: float = 2.1, dash: str = "", marker: str = "", mark_every: int = 1):
        pts = " ".join(f"{self.sx(x):.1f},{self.sy(y):.1f}" for x, y in zip(xs, ys))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        cp = f' clip-path="url(#{self.clip_id})"' if self.clip_id else ""
        self.out.append(f'  <polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{width}" '
                        f'stroke-linejoin="round" stroke-linecap="round"{da}{cp}/>')
        if marker:
            for idx, (x, y) in enumerate(zip(xs, ys)):
                if (idx % mark_every == 0 or idx == len(xs) - 1) and (not self.clip_id or self.ylim[0] <= y <= self.ylim[1]):
                    self.out.append(marker_svg(self.sx(x), self.sy(y), marker, color))

    def legend(self, lx: float, ly: float, items: list[tuple[str, str, str, str]], box_w: float = 210):
        row_h = 17
        bh = 10 + row_h * len(items)
        self.out.append(f'  <rect x="{lx:.1f}" y="{ly:.1f}" width="{box_w:.1f}" height="{bh:.1f}" '
                        f'fill="{BG_CARD}" fill-opacity="0.92" stroke="{GRID}" stroke-width="1"/>')
        for i, (label, color, dash, marker) in enumerate(items):
            cy = ly + 13 + i * row_h
            da = f' stroke-dasharray="{dash}"' if dash else ""
            self.out.append(f'  <line x1="{lx + 8:.1f}" y1="{cy:.1f}" x2="{lx + 30:.1f}" y2="{cy:.1f}" '
                            f'stroke="{color}" stroke-width="2.1"{da}/>')
            if marker:
                self.out.append(marker_svg(lx + 19, cy, marker, color, r=3.2))
            self.out.append(svg_rich(lx + 37, cy + 3.5, label, size=9.8, fill=FG))


def svg_rich(x: float, y: float, markup: str, size: float = 10.0, fill: str = FG, anchor: str = "start",
             weight: str = "400") -> str:
    """Render text with _{sub} and ^{sup} converted to crisp SVG <tspan> offsets."""
    token_re = re.compile(r"(_\{[^}]+\}|\^\{[^}]+\})")
    parts = token_re.split(markup)
    sub_sz = round(size * 0.76, 2)
    dy_sub = round(size * 0.28, 2)
    dy_sup = round(-size * 0.34, 2)
    spans: list[str] = []
    shift = 0.0
    for tok in parts:
        if not tok:
            continue
        if tok.startswith("_{") and tok.endswith("}"):
             target_dy = dy_sub - shift
             spans.append(f'<tspan dy="{target_dy:g}" font-size="{sub_sz}">{escape(tok[2:-1])}</tspan>')
             shift = dy_sub
        elif tok.startswith("^{") and tok.endswith("}"):
             target_dy = dy_sup - shift
             spans.append(f'<tspan dy="{target_dy:g}" font-size="{sub_sz}">{escape(tok[2:-1])}</tspan>')
             shift = dy_sup
        else:
            if shift != 0.0:
                spans.append(f'<tspan dy="{-shift:g}">{escape(tok)}</tspan>')
                shift = 0.0
            else:
                spans.append(escape(tok))
    return (f'  <text xml:space="preserve" x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{"".join(spans)}</text>')


# =========================================================================
# FIGURE 0.1 — Architectural evolution: Mean-field -> Bethe 2018 -> Closed-Loop MPC
# =========================================================================
def build_fig0_1():
    w, h = 780, 384
    out = svg_open(
        w, h,
        "From Open-Loop Mean-Field and Bethe Active Inference to Closed-Loop Bethe MPC",
        "Three-panel comparison using unified POMDP notation (hidden states s_k, observations o_k, actions a_k, "
        "belief states b_k, and remaining cost-to-go J(b)): (A) Open-loop mean-field active inference severs "
        "state transitions s_1 -> s_2 -> s_3 while committing upfront to a fixed action sequence pi = (a_1, a_2); "
        "(B) 2018 open-loop Bethe active inference restores pairwise state transitions along the Markov chain "
        "but keeps a fixed open-loop sequence pi = (a_1, a_2) and unclamped future beliefs; "
        "(C) Closed-loop Bethe MPC starts from current belief b_1, branches on possible observations o_2 after "
        "candidate action a_1, adapts the next action a_2 to the updated belief b_2, and scores remaining steps "
        "with continuation cost-to-go J(b_2)."
    )

    # Top shared symbol legend bar so every glyph/symbol is defined before looking at any panel
    out.append(f'  <rect x="16" y="10" width="748" height="28" fill="{BG_PLOT}" stroke="{GRID}" stroke-width="1"/>')
    # 1. Hidden state s_k
    out.append(f'  <circle cx="34" cy="24" r="8" fill="{BG_CARD}" stroke="{C_BLUE}" stroke-width="1.6"/>')
    out.append(svg_text(34, 27.5, "s", size=9.0, fill=FG, anchor="middle", weight="700"))
    out.append(svg_rich(48, 27.5, "Hidden state s_{k}", size=9.4, fill=FG))
    # 2. Observation o_k
    out.append(f'  <circle cx="178" cy="24" r="8" fill="{BG_CARD}" stroke="{C_PURPLE}" stroke-width="1.5"/>')
    out.append(svg_text(178, 27.5, "o", size=9.0, fill=C_PURPLE, anchor="middle", weight="700"))
    out.append(svg_rich(192, 27.5, "Observation o_{k}", size=9.4, fill=FG))
    # 3. Action a_k
    out.append(f'  <rect x="312" y="16" width="20" height="16" rx="3" fill="{BG_CARD}" stroke="{C_ORANGE}" stroke-width="1.5"/>')
    out.append(svg_text(322, 27.5, "a", size=9.0, fill=C_ORANGE, anchor="middle", weight="700"))
    out.append(svg_rich(338, 27.5, "Action a_{k}", size=9.4, fill=FG))
    # 4. Belief state b_k
    out.append(f'  <rect x="424" y="16" width="22" height="16" fill="{BG_CARD}" stroke="{C_GREEN}" stroke-width="1.6"/>')
    out.append(svg_text(435, 27.5, "b", size=9.0, fill=C_GREEN, anchor="middle", weight="700"))
    out.append(svg_rich(452, 27.5, "Belief state b_{k}(s_{k})", size=9.4, fill=FG))
    # 5. Cost-to-go J(b)
    out.append(f'  <rect x="602" y="16" width="22" height="16" fill="{BG_BOX}" stroke="{C_YELLOW}" stroke-width="1.5"/>')
    out.append(svg_text(613, 27.5, "J", size=9.0, fill=C_YELLOW, anchor="middle", weight="700"))
    out.append(svg_rich(630, 27.5, "Cost-to-go J(b)", size=9.4, fill=FG))

    panels = [
        (16, "(A) Open-Loop Mean-Field", "Fixed π = (a_{1}, a_{2}); independent q(s_{k})"),
        (271, "(B) Open-Loop Bethe (2018)", "Fixed π = (a_{1}, a_{2}); pairwise q(s_{k}, s_{k-1})"),
        (526, "(C) Closed-Loop Bethe MPC", "Adaptive a_{2}(b_{2}); branches on o_{2}"),
    ]
    for px, title, sub in panels:
        out.append(f'  <rect x="{px}" y="46" width="238" height="324" fill="{BG_PLOT}" stroke="{GRID}" stroke-width="1"/>')
        out.append(svg_text(px + 10, 66, title, size=11.0, fill=C_YELLOW, weight="700"))
        out.append(svg_rich(px + 10, 81, sub, size=9.1, fill=MUTED))

    # Helper to draw the pre-committed open-loop action script pi = (a_1 -> a_2) centered vertically above transitions
    def draw_open_loop_script(x_s1: float, x_s2: float, x_s3: float, px: float, stop_y: float):
        ax1 = 0.5 * (x_s1 + x_s2)
        ax2 = 0.5 * (x_s2 + x_s3)
        out.append(f'  <rect x="{px + 12}" y="92" width="214" height="28" rx="3" fill="{BG_BOX}" '
                   f'stroke="{MUTED}" stroke-dasharray="3,2" stroke-width="1"/>')
        out.append(svg_rich(px + 20, 110, "fixed π:", size=8.8, fill=MUTED))
        for ax, lbl in [(ax1, "a_{1}"), (ax2, "a_{2}")]:
            out.append(f'  <rect x="{ax - 13:.1f}" y="97" width="26" height="18" rx="3" fill="{BG_CARD}" '
                       f'stroke="{C_ORANGE}" stroke-width="1.4"/>')
            out.append(svg_rich(ax, 109.5, lbl, size=9.2, fill=C_ORANGE, anchor="middle", weight="700"))
            out.append(f'  <line x1="{ax:.1f}" y1="115" x2="{ax:.1f}" y2="{stop_y:.1f}" stroke="{C_ORANGE}" '
                       f'stroke-width="1.1" stroke-dasharray="2,2"/>')
        out.append(f'  <line x1="{ax1 + 13:.1f}" y1="106" x2="{ax2 - 13:.1f}" y2="106" stroke="{C_ORANGE}" stroke-width="1.3"/>')

    # --- Panel A: Mean-Field Open-Loop ---
    xs_a = [68, 138, 208]
    draw_open_loop_script(*xs_a, 16, stop_y=142)
    for i, cx in enumerate(xs_a, 1):
        out.append(f'  <rect x="{cx-20}" y="136" width="40" height="88" fill="{BG_BOX}" stroke="{C_RED}" '
                   f'stroke-dasharray="4,3" stroke-width="1.3"/>')
        out.append(f'  <circle cx="{cx}" cy="158" r="14" fill="{BG_CARD}" stroke="{C_BLUE}" stroke-width="1.6"/>')
        out.append(svg_rich(cx, 161.5, f"s_{{{i}}}", size=10.0, fill=FG, anchor="middle"))
        out.append(f'  <circle cx="{cx}" cy="202" r="12" fill="{BG_CARD}" stroke="{C_PURPLE}" stroke-width="1.3"/>')
        out.append(svg_rich(cx, 205.5, f"o_{{{i}}}", size=9.5, fill=C_PURPLE, anchor="middle"))
        out.append(f'  <line x1="{cx}" y1="172" x2="{cx}" y2="190" stroke="{C_PURPLE}" stroke-width="1.2"/>')
    for c1, c2 in [(82, 124), (152, 194)]:
        out.append(f'  <line x1="{c1}" y1="158" x2="{c2}" y2="158" stroke="{MUTED}" stroke-dasharray="2,3" stroke-width="1.2"/>')
        mx = 0.5 * (c1 + c2)
        out.append(svg_text(mx, 155, "×", size=12.5, fill=C_RED, anchor="middle", weight="700"))

    out.append(svg_text(28, 246, "Independent time slices:", size=9.5, fill=FG, weight="700"))
    out.append(svg_rich(28, 266, "− Cuts s_{k-1} → s_{k} transitions", size=9.1, fill=C_RED))
    out.append(svg_text(28, 282, "  (hallucinates impossible jumps)", size=8.9, fill=MUTED))
    out.append(svg_rich(28, 301, "− Fixed open-loop script π", size=9.1, fill=C_RED))
    out.append(svg_text(28, 320, "− Patched via ad-hoc EFE bonuses:", size=9.1, fill=C_ORANGE))
    out.append(svg_text(28, 336, "  Shannon novelty & ambiguity", size=8.9, fill=C_ORANGE))
    out.append(svg_rich(28, 357, "Open-loop sequences: |A|^{T}", size=9.1, fill=MUTED, weight="700"))

    # --- Panel B: 2018 Bethe Open-Loop ---
    xs_b = [323, 393, 463]
    draw_open_loop_script(*xs_b, 271, stop_y=138)
    out.append(f'  <rect x="301" y="138" width="184" height="40" fill="{BG_BOX}" stroke="{C_GREEN}" stroke-width="1.4"/>')
    for i, cx in enumerate(xs_b, 1):
        out.append(f'  <circle cx="{cx}" cy="158" r="14" fill="{BG_CARD}" stroke="{C_BLUE}" stroke-width="1.6"/>')
        out.append(svg_rich(cx, 161.5, f"s_{{{i}}}", size=10.0, fill=FG, anchor="middle"))
        out.append(f'  <circle cx="{cx}" cy="202" r="12" fill="{BG_CARD}" stroke="{C_PURPLE}" stroke-width="1.3"/>')
        out.append(svg_rich(cx, 205.5, f"o_{{{i}}}", size=9.5, fill=C_PURPLE, anchor="middle"))
        out.append(f'  <line x1="{cx}" y1="172" x2="{cx}" y2="190" stroke="{C_PURPLE}" stroke-width="1.2"/>')
    for c1, c2 in [(337, 379), (407, 449)]:
        out.append(f'  <line x1="{c1}" y1="154" x2="{c2}" y2="154" stroke="{C_GREEN}" stroke-width="1.6"/>')
        out.append(f'  <line x1="{c2}" y1="162" x2="{c1}" y2="162" stroke="{C_ORANGE}" stroke-width="1.5"/>')

    out.append(svg_text(283, 246, "Pairwise Markov chain:", size=9.5, fill=FG, weight="700"))
    out.append(svg_text(283, 266, "+ Exact transitions (no jumps)", size=9.1, fill=C_GREEN))
    out.append(svg_rich(283, 285, "+ Joint KL objective D_{KL}(q || P_{V})", size=9.1, fill=C_GREEN))
    out.append(svg_text(283, 304, "− Unclamped future q tilts dynamics", size=9.1, fill=C_RED))
    out.append(svg_rich(283, 320, "  (optimistic −ln E[e^{−V}] score)", size=8.9, fill=MUTED))
    out.append(svg_rich(283, 339, "− Fixed script π: a_{2} ignores o_{2}", size=9.1, fill=C_RED))
    out.append(svg_rich(283, 357, "Open-loop sequences: |A|^{T}", size=9.1, fill=MUTED, weight="700"))

    # --- Panel C: Closed-Loop Bethe MPC ---
    # Start at current belief b_1 (x=534..562, cy=160)
    out.append(f'  <rect x="534" y="148" width="28" height="24" fill="{BG_CARD}" stroke="{C_GREEN}" stroke-width="1.7"/>')
    out.append(svg_rich(548, 163.5, "b_{1}", size=9.8, fill=C_GREEN, anchor="middle", weight="700"))

    # Branch 1 (top, highlighted): informative action a_1 ("search") -> splits on observation o_2 into b_2^(1), b_2^(2)
    out.append(f'  <line x1="562" y1="155" x2="578" y2="128" stroke="{C_ORANGE}" stroke-width="1.6"/>')
    out.append(f'  <rect x="578" y="119" width="26" height="18" rx="3" fill="{BG_CARD}" stroke="{C_ORANGE}" stroke-width="1.6"/>')
    out.append(svg_rich(591, 131.5, "a_{1}", size=9.2, fill=C_ORANGE, anchor="middle", weight="700"))
    out.append(svg_text(591, 112, "search", size=8.3, fill=C_YELLOW, anchor="middle"))

    for oy, o_lbl, b_lbl, a_lbl in [
        (105, "o_{2}^{(1)}", "b_{2}^{(1)}", "a_{2}^{(1)}"),
        (147, "o_{2}^{(2)}", "b_{2}^{(2)}", "a_{2}^{(2)}"),
    ]:
        out.append(f'  <line x1="604" y1="128" x2="640" y2="{oy}" stroke="{C_PURPLE}" stroke-width="1.4"/>')
        lbl_y = oy - 3 if oy < 128 else oy + 13
        out.append(svg_rich(620, lbl_y, o_lbl, size=8.4, fill=C_PURPLE, anchor="middle"))
        # Updated belief b_2^(i)
        out.append(f'  <rect x="640" y="{oy - 10}" width="38" height="20" fill="{BG_CARD}" stroke="{C_GREEN}" stroke-width="1.4"/>')
        out.append(svg_rich(659, oy + 3.5, b_lbl, size=8.8, fill=C_GREEN, anchor="middle"))
        # Conditional next action a_2^(i)
        out.append(f'  <line x1="678" y1="{oy}" x2="687" y2="{oy}" stroke="{C_ORANGE}" stroke-width="1.3"/>')
        out.append(f'  <rect x="687" y="{oy - 9}" width="36" height="18" rx="3" fill="{BG_CARD}" stroke="{C_ORANGE}" stroke-width="1.3"/>')
        out.append(svg_rich(705, oy + 3.5, a_lbl, size=8.6, fill=C_ORANGE, anchor="middle"))
        # Leaf cost-to-go J
        out.append(f'  <line x1="723" y1="{oy}" x2="732" y2="{oy}" stroke="{C_YELLOW}" stroke-width="1.3"/>')
        out.append(f'  <rect x="732" y="{oy - 10}" width="24" height="20" fill="{BG_BOX}" stroke="{C_YELLOW}" stroke-width="1.4"/>')
        out.append(svg_text(744, oy + 3.5, "J", size=9.2, fill=C_YELLOW, anchor="middle", weight="700"))

    # Branch 2 (bottom, muted): uninformative action a_1' ("guess") -> unresolved b_2 -> blind a_2 -> higher J
    oy_b = 196
    out.append(f'  <line x1="562" y1="166" x2="578" y2="{oy_b}" stroke="{MUTED}" stroke-width="1.4"/>')
    out.append(f'  <rect x="578" y="{oy_b - 9}" width="26" height="18" rx="3" fill="{BG_CARD}" stroke="{MUTED}" stroke-width="1.3"/>')
    out.append(svg_rich(591, oy_b + 3.5, "a_{1}'", size=9.0, fill=MUTED, anchor="middle"))
    out.append(svg_text(591, oy_b + 19, "guess", size=8.3, fill=MUTED, anchor="middle"))
    out.append(f'  <line x1="604" y1="{oy_b}" x2="640" y2="{oy_b}" stroke="{MUTED}" stroke-width="1.3"/>')
    out.append(svg_text(622, oy_b - 4, "no cue", size=7.8, fill=MUTED, anchor="middle"))
    out.append(f'  <rect x="640" y="{oy_b - 10}" width="38" height="20" fill="{BG_CARD}" stroke="{MUTED}" stroke-width="1.2"/>')
    out.append(svg_rich(659, oy_b + 3.5, "b_{2}", size=9.0, fill=MUTED, anchor="middle"))
    out.append(f'  <line x1="678" y1="{oy_b}" x2="687" y2="{oy_b}" stroke="{MUTED}" stroke-width="1.2"/>')
    out.append(f'  <rect x="687" y="{oy_b - 9}" width="36" height="18" rx="3" fill="{BG_CARD}" stroke="{MUTED}" stroke-width="1.2"/>')
    out.append(svg_rich(705, oy_b + 3.5, "a_{2}", size=9.0, fill=MUTED, anchor="middle"))
    out.append(f'  <line x1="723" y1="{oy_b}" x2="732" y2="{oy_b}" stroke="{MUTED}" stroke-width="1.2"/>')
    out.append(f'  <rect x="732" y="{oy_b - 10}" width="24" height="20" fill="{BG_BOX}" stroke="{MUTED}" stroke-width="1.2"/>')
    out.append(svg_text(744, oy_b + 3.5, "J", size=9.2, fill=MUTED, anchor="middle"))

    out.append(svg_text(538, 246, "Belief filter + conditional tree:", size=9.5, fill=FG, weight="700"))
    out.append(svg_text(538, 266, "+ Clamped true P(s'|s,a) P(o'|s')", size=9.1, fill=C_GREEN))
    out.append(svg_rich(538, 285, "+ Branches on o_{2} → updates b_{2}", size=9.1, fill=C_GREEN))
    out.append(svg_rich(538, 304, "+ Next action a_{2} adapts to b_{2}", size=9.1, fill=C_GREEN))
    out.append(svg_rich(538, 323, "+ Resolved beliefs lower J(b_{2})", size=9.1, fill=C_YELLOW))
    out.append(svg_text(538, 339, "  (exploration with 0 bonus term)", size=8.9, fill=C_YELLOW))
    out.append(svg_rich(538, 357, "Feedback policies: π_{k}(a_{k} | b_{k})", size=9.1, fill=C_YELLOW, weight="700"))

    out.append("</svg>\n")
    (OUT_DIR / "fig0_1_paradigm_evolution.svg").write_text("\n".join(out))


# =========================================================================
# FIGURE 0.2 — 2018 4x4 Grid paths (Bethe vs Closed-Loop) + T-Maze Phase Boundary
# =========================================================================
def build_fig0_2(grid: dict, tmaze: dict):
    w, h = 780, 320
    out = svg_open(
        w, h,
        "2018 Noisy Grid World Revisited and T-Maze Dual-Control Phase Boundary",
        "Panels A and B compare realized trajectories over 4,000 episodes on the 2018 4x4 grid world: "
        "open-loop Bethe averaged selection biases East first (63%, 97.2% goal) due to path counting, whereas "
        "exact closed-loop MPC ties East and North 50/50 (100% goal). Panel C shows the T-maze dual-control "
        "phase boundary where closed-loop MPC visits the cue iff reward > 2 x move cost."
    )

    def draw_grid_panel(ox: float, oy: float, res: dict, label: str, sub: str, flow_col: str):
        out.append(svg_text(ox, oy - 22, label, size=11.5, fill=C_YELLOW, weight="700"))
        out.append(svg_text(ox, oy - 7, sub, size=9.5, fill=MUTED))
        cell = 54
        size = 4 * cell
        out.append(f'  <rect x="{ox}" y="{oy}" width="{size}" height="{size}" fill="{BG_PLOT}" stroke="{GRID}" stroke-width="1"/>')
        acc = {0: 0.5, 1: 0.5, 2: 2 / 3, 3: 1.0}

        def ctr(s: int) -> tuple[float, float]:
            gx, gy = s % 4, s // 4
            return ox + (gx + 0.5) * cell, oy + (3 - gy + 0.5) * cell

        for s in range(16):
            cx, cy = ctr(s)
            out.append(f'  <rect x="{cx - cell/2 + 2:.1f}" y="{cy - cell/2 + 2:.1f}" width="{cell - 4}" height="{cell - 4}" '
                       f'fill="{BG_CARD}" stroke="{GRID}" stroke-width="0.8"/>')
            r_fog = 2.5 + 26 * (1.0 - acc[s % 4])
            out.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_fog:.1f}" fill="{MUTED}" fill-opacity="0.22"/>')

        eps = sum(res["first_action"])
        used = [[a + b for a, b in zip(ra, rb)] for ra, rb in zip(res["edges_succeeded"], res["edges_failed"])]
        for s in range(16):
            for t in range(s + 1, 16):
                sh = (used[s][t] + used[t][s]) / eps
                if sh < 0.005:
                    continue
                (x1, y1), (x2, y2) = ctr(s), ctr(t)
                sw = 1.4 + 10.5 * sh
                out.append(f'  <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                           f'stroke="{flow_col}" stroke-width="{sw:.1f}" stroke-linecap="round" stroke-opacity="0.88"/>')

        for tag, st, col in [("START", 1, C_ORANGE), ("GOAL", 11, C_GREEN)]:
            cx, cy = ctr(st)
            out.append(f'  <rect x="{cx - cell/2 + 3:.1f}" y="{cy - cell/2 + 3:.1f}" width="{cell - 6}" height="{cell - 6}" '
                       f'fill="none" stroke="{col}" stroke-width="1.8"/>')
            out.append(svg_text(cx, cy - cell / 2 + 14, tag, size=8.5, fill=col, anchor="middle", weight="700"))
        out.append(svg_text(ox + size / 2, oy + size + 18, "West (50% acc)  --->  East (100% acc)", size=9.3, fill=MUTED, anchor="middle"))

    fixed = grid["settings"]["fixed_start"]
    draw_grid_panel(18, 48, fixed["bethe_averaged"], "(A) 2018 Bethe (Averaged)", "East 1st: 63% | Goal: 97.2%", C_ORANGE)
    draw_grid_panel(254, 48, fixed["closed_loop_exact"], "(B) Closed-Loop Exact MPC", "East 1st: 47% (tie) | Goal: 100%", C_BLUE)

    # Panel C: T-maze phase heatmap
    ox, oy, pw, ph = 528, 48, 224, 216
    out.append(svg_text(ox, oy - 22, "(C) T-Maze Detour Phase Map", size=11.5, fill=C_YELLOW, weight="700"))
    out.append(svg_text(ox, oy - 7, "Cue advantage (nats), 1,681 tasks", size=9.5, fill=MUTED))
    rewards = tmaze["phase"]["rewards"]
    mcosts = tmaze["phase"]["move_costs"]
    adv = tmaze["phase"]["advantage"]
    rows = list(range(0, len(rewards), 2))
    cols = list(range(0, len(mcosts), 2))
    nr, nc = len(rows), len(cols)
    cw, ch = pw / nc, ph / nr

    def div_hex(v: float) -> str:
        # Diverging around 0.0: negative -> coral/brown (#8f3f31..#ff6b57), zero -> #32302f, positive -> #83a598/#b8bb26
        t = max(-1.0, min(1.0, v / 0.8))
        if abs(t) < 1e-6:
            return "#3c3836"
        if t > 0:
            r = int(50 + t * (131 - 50))
            g = int(48 + t * (192 - 48))
            b = int(47 + t * (152 - 47))
        else:
            s = -t
            r = int(50 + s * (235 - 50))
            g = int(48 + s * (95 - 48))
            b = int(47 + s * (75 - 47))
        return f"#{r:02x}{g:02x}{b:02x}"

    for ir, r_idx in enumerate(rows):
        for ic, c_idx in enumerate(cols):
            val = adv[r_idx][c_idx]
            rx = ox + ic * cw
            ry = oy + (nr - 1 - ir) * ch
            out.append(f'  <rect x="{rx:.1f}" y="{ry:.1f}" width="{cw + 0.4:.1f}" height="{ch + 0.4:.1f}" fill="{div_hex(val)}"/>')
    out.append(f'  <rect x="{ox}" y="{oy}" width="{pw}" height="{ph}" fill="none" stroke="{FG}" stroke-width="1"/>')
    # Exact boundary r = 2 * c_move: from (c=0, r=0) bottom-left to (c=0.5, r=1.0) top-right
    out.append(f'  <line x1="{ox + cw/2:.1f}" y1="{oy + ph - ch/2:.1f}" x2="{ox + pw - cw/2:.1f}" y2="{oy + ch/2:.1f}" '
               f'stroke="{C_YELLOW}" stroke-width="2.4" stroke-dasharray="5,3"/>')
    out.append(svg_text(ox + 12, oy + 26, "READS CUE", size=10.2, fill=FG, weight="700"))
    out.append(svg_text(ox + 12, oy + 40, "(r > 2c)", size=9.2, fill=C_YELLOW))
    out.append(svg_text(ox + pw - 10, oy + ph - 24, "STAYS PUT", size=10.2, fill=FG, anchor="end", weight="700"))
    out.append(svg_text(ox + pw - 10, oy + ph - 10, "(r < 2c)", size=9.2, fill=FG, anchor="end"))
    for frac, lbl in [(0.0, "0.0"), (0.5, "0.25"), (1.0, "0.50")]:
        tx = ox + cw / 2 + frac * (pw - cw)
        out.append(svg_text(tx, oy + ph + 14, lbl, size=9.5, fill=MUTED, anchor="middle"))
    for frac, lbl in [(0.0, "0.0"), (0.5, "0.5"), (1.0, "1.0")]:
        ty = oy + ph - ch / 2 - frac * (ph - ch)
        out.append(svg_text(ox - 6, ty + 3.5, lbl, size=9.5, fill=MUTED, anchor="end"))
    out.append(svg_text(ox + pw / 2, oy + ph + 30, "Step move cost c (nats)", size=10.0, fill=FG, anchor="middle"))
    out.append(svg_text(ox - 34, oy + ph / 2, "Goal reward r (nats)", size=10.0, fill=FG, anchor="middle", rotate=-90))

    out.append("</svg>\n")
    (OUT_DIR / "fig0_2_grid_tmaze_contrast.svg").write_text("\n".join(out))


# =========================================================================
# FIGURE 1.1 — Geometry of DeGroot Entropy vs. Shannon Entropy
# =========================================================================
def build_fig1_1():
    w, h = 780, 310
    out = svg_open(
        w, h,
        "DeGroot Value-Weighted Uncertainty versus Shannon Entropy",
        "Panel A shows how action continuation costs on a belief simplex form a concave lower envelope J(b) whose "
        "gap above the full-information oracle defines DeGroot uncertainty H_V[b] (Howard's EVPI). Panel B contrasts "
        "DeGroot uncertainty against Shannon entropy H[b], showing that DeGroot uncertainty has kinks only at decision "
        "boundaries and is identically zero on task-irrelevant Noisy-TV distractors."
    )

    # Panel A: Continuation cost envelope on binary belief b = P(Left rewarded) in [0, 1]
    ax1 = Axes(out, 62, 46, 305, 215, (0.0, 1.0), (-1.65, 1.65))
    ax1.grid_and_ticks(
        [(0.0, "0.0"), (0.25, "0.25"), (0.5, "0.50"), (0.75, "0.75"), (1.0, "1.0")],
        [(-1.4, "-1.4"), (-0.7, "-0.7"), (0.0, "0.0"), (0.7, "+0.7"), (1.4, "+1.4")],
        xlabel="Belief b = P(Left rewarded)",
        ylabel="Expected cost (nats)",
        title="(A) Concave Cost Envelope & EVPI",
        subtitle="Two-arm choice + Stay (r = 1.5, c = 0.1)"
    )
    bs = np.linspace(0.0, 1.0, 201)
    v_left = 0.1 + (-1.5 * bs + 1.5 * (1.0 - bs))   # 1.6 - 3b
    v_right = 0.1 + (1.5 * bs - 1.5 * (1.0 - bs))   # -1.4 + 3b
    v_stay = np.zeros_like(bs)
    env = np.minimum(v_stay, np.minimum(v_left, v_right))
    oracle = np.full_like(bs, -1.4)

    # Shaded DeGroot gap H_V[b] = env - oracle
    ax1.band(bs, oracle, env, C_YELLOW, opacity=0.18)
    ax1.line(bs, v_left, C_BLUE, width=1.5, dash="5,4")
    ax1.line(bs, v_right, C_PURPLE, width=1.5, dash="2,3")
    ax1.line(bs, v_stay, MUTED, width=1.4, dash="6,3,2,3")
    ax1.line(bs, oracle, C_GREEN, width=1.8, dash="4,2")
    ax1.line(bs, env, C_YELLOW, width=2.6)

    # Vertical EVPI arrow at b = 0.5
    x5 = ax1.sx(0.5)
    out.append(f'  <line x1="{x5:.1f}" y1="{ax1.sy(0.0):.1f}" x2="{x5:.1f}" y2="{ax1.sy(-1.4):.1f}" '
               f'stroke="{C_ORANGE}" stroke-width="2.2"/>')
    out.append(marker_svg(x5, ax1.sy(0.0), "circle", C_ORANGE, r=3.8))
    out.append(marker_svg(x5, ax1.sy(-1.4), "diamond", C_GREEN, r=3.8))
    out.append(f'  <rect x="{x5 - 56:.1f}" y="{ax1.sy(-0.75) - 11:.1f}" width="112" height="17" fill="{BG_PLOT}" fill-opacity="0.88"/>')
    out.append(svg_rich(x5, ax1.sy(-0.75) + 2, "H_{V}[0.5] = 1.40", size=9.6, fill=C_ORANGE, anchor="middle", weight="700"))
    out.append(svg_rich(ax1.sx(0.04), ax1.sy(-1.54), "Oracle E_{b}[min V_{a'}] = -1.40", size=9.1, fill=C_GREEN))
    out.append(svg_text(ax1.sx(0.14), ax1.sy(1.40), "Go Left", size=9.2, fill=C_BLUE))
    out.append(svg_text(ax1.sx(0.86), ax1.sy(1.40), "Go Right", size=9.2, fill=C_PURPLE, anchor="end"))
    out.append(svg_text(ax1.sx(0.05), ax1.sy(0.12), "Stay (0)", size=9.0, fill=MUTED))
    out.append(svg_rich(ax1.sx(0.76), ax1.sy(-0.56), "J(b)", size=9.6, fill=C_YELLOW, weight="700"))

    # Panel B: DeGroot H_V[b] vs Shannon H[b] vs Noisy-TV H[b_TV] on truthful 0..3.05 y-axis
    ax2 = Axes(out, 445, 46, 310, 215, (0.0, 1.0), (-0.12, 3.05))
    ax2.grid_and_ticks(
        [(0.0, "0.0"), (0.25, "0.25"), (0.5, "0.50"), (0.75, "0.75"), (1.0, "1.0")],
        [(0.0, "0.0"), (0.7, "0.7"), (1.4, "1.4"), (2.1, "2.1"), (2.8, "2.8")],
        xlabel="Belief b in [0, 1]",
        ylabel="Uncertainty (nats)",
        title="(B) DeGroot vs. Shannon Uncertainty",
        subtitle="Decision-boundary kinks vs. unweighted entropy"
    )
    hv = env - oracle
    shannon = -np.where(bs > 0, bs * np.log(np.maximum(bs, 1e-12)), 0.0) - np.where(
        1 - bs > 0, (1 - bs) * np.log(np.maximum(1 - bs, 1e-12)), 0.0
    )
    hv_tv = np.zeros_like(bs)
    shannon_tv = np.full_like(bs, math.log(16.0))

    ax2.line(bs, hv, C_YELLOW, width=2.5)
    ax2.line(bs, shannon, C_ORANGE, width=2.1, dash="6,3")
    ax2.line(bs, hv_tv, C_GREEN, width=2.3, dash="2,3")
    ax2.line(bs, shannon_tv, C_RED, width=1.8, dash="4,2,1,2")
    out.append(svg_rich(ax2.sx(0.50), ax2.sy(2.86), "Noisy TV Shannon H[b_{TV}] = ln 16 = 2.77", size=9.1, fill=C_RED, anchor="middle"))
    ax2.legend(456, 78, [
        ("DeGroot H_{V}[b] (task)", C_YELLOW, "", ""),
        ("Shannon H[b] (binary)", C_ORANGE, "6,3", ""),
        ("DeGroot H_{V}[b_{TV}] = 0 (TV)", C_GREEN, "2,3", ""),
    ], box_w=192)

    out.append("</svg>\n")
    (OUT_DIR / "fig1_1_degroot_vs_shannon.svg").write_text("\n".join(out))


# =========================================================================
# FIGURE 1.2 — Multi-Armed Bandit Regret Benchmarks (T=10^6 Stationary, Noisy-TV, Shared-SMiLe Switching)
# =========================================================================
def build_fig1_2(bandits: dict):
    w, h = 780, 352
    out = svg_open(
        w, h,
        "Open-Ended Bayesian Multi-Armed Bandit Benchmarks: Shannon EFE versus Closed-Loop DeGroot G_CL",
        "Three-panel open-ended 10-arm bandit comparison (shaded 95% CI): "
        "(A) Stationary 10-arm bandit (0.60 vs 0.50) over T = 10^6 trials on a log-trial axis, showing Shannon EFE "
        "diverging above Bayes-UCB and Optimistic TS while DeGroot G_CL stays logarithmic; "
        "(B) Stationary 10-arm bandit plus a zero-reward M=100-symbol Noisy-TV arm over 500 trials; "
        "(C) Dynamic switching 10-arm bandit (rho = 0.02, T = 10,000) where all four controllers share the variational SMiLe learning rule."
    )

    styles = [
        ("degroot_mpc", "DeGroot MPC (G_{CL})", C_YELLOW, "", "circle"),
        ("efe_shannon", "ActInf EFE (λ = 0.2)", C_RED, "6,3", "triangle"),
        ("bayes_ucb", "Bayesian UCB", C_BLUE, "4,3", "square"),
        ("opt_thompson", "Optimistic TS", C_PURPLE, "2,3", "diamond"),
    ]

    # --- Panel A: Stationary K=10 up to T = 10^6 on semi-log axis (y capped at 1000 to show ln t lines + crossover) ---
    reg_a = bandits["regimes"]["stationary"]
    xs_a = np.array(reg_a["trials"], dtype=float)
    ymax_a = 1000.0
    ax_a = Axes(out, 58, 48, 186, 212, (100.0, 1_000_000.0), (0.0, ymax_a), xlog=True, clip_id="clip-fig12-a")
    ax_a.grid_and_ticks(
        [(1e2, "10^{2}"), (1e3, "10^{3}"), (1e4, "10^{4}"), (1e5, "10^{5}"), (1e6, "10^{6}")],
        [(0, "0"), (500, "500"), (1000, "1000")],
        xlabel="Trial t (log scale)",
        ylabel="Cumulative regret",
        title="(A) Stationary 10-Arm",
        subtitle="θ* = 0.60 vs 0.50, T = 10^{6}",
    )
    for key, _, col, dash, mk in styles:
        cd = reg_a["controllers"][key]
        mean = np.array(cd["mean"], dtype=float)
        ci = np.array(cd["ci95"], dtype=float)
        ax_a.band(xs_a, np.maximum(0.0, mean - ci), mean + ci, col, opacity=0.15)
        ax_a.line(xs_a, mean, col, width=2.0, dash=dash, marker=mk, mark_every=9)
    # Callout where Shannon EFE shoots off the top of the semi-log window toward 10,556 at T = 10^6
    out.append(svg_rich(ax_a.sx(7.5e4) - 4, ax_a.sy(915), "↑ 10,556 at 10^{6}", size=8.8, fill=C_RED, anchor="end", weight="700"))
    out.append(svg_text(ax_a.sx(7.5e4) - 4, ax_a.sy(835), "(10.5% stuck)", size=8.4, fill=C_RED, anchor="end"))

    # --- Panel B: Stationary K=10 + Noisy-TV Arm 11 over 500 trials ---
    reg_b = bandits["regimes"]["noisy_tv"]
    xs_b = np.array(reg_b["trials"], dtype=float)
    ymax_b = 200.0
    ax_b = Axes(out, 304, 48, 186, 212, (0.0, float(xs_b[-1])), (0.0, ymax_b))
    ax_b.grid_and_ticks(
        [(0, "0"), (250, "250"), (500, "500")],
        [(0, "0"), (100, "100"), (200, "200")],
        xlabel="Trial t",
        ylabel="",
        title="(B) + Noisy-TV Arm",
        subtitle="Arm 11: θ = 0, M = 100",
    )
    for key, _, col, dash, mk in styles:
        cd = reg_b["controllers"][key]
        mean = np.array(cd["mean"], dtype=float)
        ci = np.array(cd["ci95"], dtype=float)
        ax_b.band(xs_b, np.maximum(0.0, mean - ci), mean + ci, col, opacity=0.15)
        ax_b.line(xs_b, mean, col, width=2.0, dash=dash, marker=mk, mark_every=10)
    out.append(svg_text(ax_b.sx(175), ax_b.sy(168), "56.4% TV pulls", size=8.6, fill=C_RED, weight="700"))

    # --- Panel C: Switching K=10, rho=0.02, T=10,000, shared SMiLe (regret rate R_t / t) ---
    reg_c = bandits["regimes"]["switching"]
    xs_c = np.array(reg_c["trials"], dtype=float)
    ax_c = Axes(out, 574, 48, 186, 212, (0.0, float(xs_c[-1])), (0.12, 0.18))
    ax_c.grid_and_ticks(
        [(0, "0"), (5000, "5k"), (10000, "10k")],
        [(0.12, "0.12"), (0.14, "0.14"), (0.16, "0.16"), (0.18, "0.18")],
        xlabel="Trial t",
        ylabel="Regret rate",
        title="(C) Switching (SMiLe)",
        subtitle="K = 10, ρ = 0.02, shared",
    )
    for key, _, col, dash, mk in styles:
        cd = reg_c["controllers"][key]
        mean = np.array(cd["mean"], dtype=float)
        ci = np.array(cd["ci95"], dtype=float)
        ax_c.band(xs_c, mean - ci, mean + ci, col, opacity=0.15)
        ax_c.line(xs_c, mean, col, width=2.0, dash=dash, marker=mk, mark_every=25)
    # Also overlay the 5x retuned switching EFE (lambda = 1.0, i.e., lambda_2021 = 0.50 from Marković et al. 2021)
    cd_tuned = reg_c["controllers"]["efe_shannon_tuned"]
    m_tuned = np.array(cd_tuned["mean"], dtype=float)
    ci_tuned = np.array(cd_tuned["ci95"], dtype=float)
    ax_c.band(xs_c, m_tuned - ci_tuned, m_tuned + ci_tuned, C_ORANGE, opacity=0.15)
    ax_c.line(xs_c, m_tuned, C_ORANGE, width=1.9, dash="6,2,1.5,2")
    out.append(svg_text(ax_c.sx(5200), ax_c.sy(0.1265), "EFE retuned (λ = 1.0)", size=8.5, fill=C_ORANGE, anchor="middle", weight="700"))

    # Shared bottom legend across full width
    lx, ly = 58, 322
    out.append(f'  <rect x="{lx}" y="{ly-13}" width="702" height="24" fill="{BG_PLOT}" stroke="{GRID}" stroke-width="1"/>')
    offsets = [70, 250, 448, 595]
    for (key, lbl, col, dash, mk), px in zip(styles, offsets):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'  <line x1="{px}" y1="{ly-1}" x2="{px+22}" y2="{ly-1}" stroke="{col}" stroke-width="2.1"{da}/>')
        out.append(marker_svg(px + 11, ly - 1, mk, col, r=3.1))
        out.append(svg_rich(px + 28, ly + 3, lbl, size=9.6, fill=FG))
    out.append(svg_text(752, ly + 3, "(95% CI)", size=8.8, fill=MUTED, anchor="end"))

    out.append("</svg>\n")
    (OUT_DIR / "fig1_2_bandit_regret_benchmarks.svg").write_text("\n".join(out))


# =========================================================================
# FIGURE 2.1 — Markovian Habit State Augmentation & Four Finite-Beta Backups
# =========================================================================
def build_fig2_1():
    w, h = 780, 310
    out = svg_open(
        w, h,
        "Action-Transition Habit Priors and Finite-Precision Backup Comparison",
        "Panel A compares open-loop policy sequence priors (|A|^T size) against closed-loop state augmentation "
        "(s_t, a_{t-1}) of size (|A|+1)|S| with zero added belief uncertainty. Panel B plots first-action Cue "
        "probability across four finite-precision constructions on the T-maze, showing Jensen's inequality gap."
    )

    # Panel A schematic
    out.append(f'  <rect x="16" y="44" width="352" height="236" fill="{BG_PLOT}" stroke="{GRID}" stroke-width="1"/>')
    out.append(svg_text(16, 24, "(A) Sequence Prior vs. Action-Memory Prior", size=11.5, fill=C_YELLOW, weight="700"))
    out.append(svg_text(16, 38, "Replacing |A|^T sequence tables with q_0(a_t | a_{t-1}, c)", size=9.5, fill=MUTED))

    # Top box: 2021 Sequence habit
    out.append(f'  <rect x="30" y="58" width="324" height="84" fill="{BG_BOX}" stroke="{C_RED}" stroke-dasharray="4,3" stroke-width="1.2"/>')
    out.append(svg_text(40, 76, "2021 Sequence Prior: p(pi | c), pi in A^T", size=10.2, fill=C_ORANGE, weight="700"))
    out.append(svg_text(40, 95, "- Enumerates |A|^T open-loop strings (4^6 = 4,096)", size=9.3, fill=FG))
    out.append(svg_text(40, 112, "- Cannot branch on mid-trial observations o_1..o_{T-1}", size=9.3, fill=FG))
    out.append(svg_text(40, 129, "- Habit applies to whole script, not step transitions", size=9.3, fill=MUTED))

    # Bottom box: Closed-loop KL habit
    out.append(f'  <rect x="30" y="156" width="324" height="110" fill="{BG_BOX}" stroke="{C_GREEN}" stroke-width="1.4"/>')
    out.append(svg_text(40, 174, "Closed-Loop KL Habit: (s_t, a_{t-1}) + Soft Backup", size=10.2, fill=C_GREEN, weight="700"))
    out.append(svg_text(40, 193, "+ State size (|A|+1)|S|; a_{t-1} is known (0 entropy!)", size=9.3, fill=FG))
    out.append(svg_text(40, 210, "+ Step cost: (1/beta) D_KL(pi_t(.|b_t,a_{t-1}) || q_0)", size=9.3, fill=FG))
    out.append(svg_text(40, 229, "+ Exact override law (sticky p_stay vs p_switch):", size=9.3, fill=C_YELLOW))
    out.append(svg_text(40, 248, "  EVSI + Delta V > (1/beta) ln(p_stay / p_switch)", size=9.6, fill=C_YELLOW, weight="700"))

    # Panel B: Exact analytical curves for the 4 finite-beta backups on Task A (r = 1.5, c = 0.1)
    betas = np.linspace(0.25, 8.0, 80)
    p_root, p_si, p_soft, p_tree = [], [], [], []
    for b in betas:
        # 1. Root softmax on hard-min Q* = [0, 0.1, 0.1, -1.3]
        w_r = np.exp(-b * np.array([0.0, 0.1, 0.1, -1.3]))
        p_root.append(w_r[3] / w_r.sum())

        # 2. SI Boltzmann average recursion: stage-2 Q_cue = [0, 0, -1.4, 1.6] (stay at cue=0, cue=0, reward=-1.4, shock=1.6)
        # Wait: in T-maze envs.py, at cue: stay=0, cue=0, left=-1.4/1.6, right=1.6/-1.4
        q_cue2 = np.array([0.0, -1.4, 1.6, 0.0])
        sig_cue2 = np.exp(-b * q_cue2); sig_cue2 /= sig_cue2.sum()
        v_si_cue = float(sig_cue2 @ q_cue2)
        q_ctr2 = np.array([0.0, 0.1, 0.1, 0.1])
        sig_ctr2 = np.exp(-b * q_ctr2); sig_ctr2 /= sig_ctr2.sum()
        v_si_ctr = float(sig_ctr2 @ q_ctr2)
        w_si = np.exp(-b * np.array([v_si_ctr, 0.1, 0.1, 0.1 + v_si_cue]))
        p_si.append(w_si[3] / w_si.sum())

        # 3. Recursive soft-min (Eq. 16 / bethe-mpc priors.py): V_b = -(1/b) ln(mean exp(-b Q))
        v_sm_cue = -math.log(np.exp(-b * q_cue2).mean()) / b
        v_sm_ctr = -math.log(np.exp(-b * q_ctr2).mean()) / b
        w_sm = np.exp(-b * np.array([v_sm_ctr, 0.1, 0.1, 0.1 + v_sm_cue]))
        p_soft.append(w_sm[3] / w_sm.sum())

        # 4. Tree-level Gibbs (2 equally likely observations at cue: P(o1)=0.5 each -> power 1 instead of 0.5 inside sum!)
        # Product over 2 observations at cue: (mean_a exp(-b * 0.5 * q_cue2))^2
        z_tree_cue = math.exp(-b * 0.1) * (float(np.exp(-b * 0.5 * q_cue2).mean()) ** 2)
        z_tree_ctr = float(np.exp(-b * q_ctr2).mean())  # 1 deterministic observation at centre
        z_tree_arm = math.exp(-b * 0.1) * (float(np.exp(-b * 0.5 * np.array([-1.5, 1.5])).mean()) ** 0)  # absorbing: 4 zero-cost actions, V=+-1.5 -> E[V]=0!
        # Wait: in absorbing arm, P(cheese)=0.5, P(shock)=0.5, g(cheese, a1)=-1.5, g(shock, a1)=+1.5 for all 4 a1:
        # prod_{o1} (mean_{a1} exp(-b * 0.5 * V(o1))) = exp(+0.75 b) * exp(-0.75 b) = 1.0!
        z_all = np.array([z_tree_ctr, math.exp(-b * 0.1), math.exp(-b * 0.1), z_tree_cue])
        p_tree.append(z_all[3] / z_all.sum())

    ax = Axes(out, 430, 44, 326, 218, (0.0, 8.0), (0.15, 1.05))
    ax.grid_and_ticks(
        [(0, "0"), (2, "2"), (4, "4"), (6, "6"), (8, "8")],
        [(0.25, "25%"), (0.50, "50%"), (0.75, "75%"), (1.0, "100%")],
        xlabel="Inverse temperature / precision beta",
        ylabel="P(first action = Cue)",
        title="(B) Four Finite-Beta Constructions",
        subtitle="T-maze (r = 1.5); agree only as beta -> inf"
    )
    ax.line(betas, p_root, C_ORANGE, width=2.0, dash="6,3", marker="square", mark_every=16)
    ax.line(betas, p_si, C_BLUE, width=2.0, dash="4,2", marker="triangle", mark_every=16)
    ax.line(betas, p_soft, C_YELLOW, width=2.4, dash="", marker="circle", mark_every=16)
    ax.line(betas, p_tree, C_PURPLE, width=2.0, dash="2,3", marker="diamond", mark_every=16)

    ax.legend(532, 168, [
        ("Root softmax on Q*", C_ORANGE, "6,3", "square"),
        ("SI Boltzmann avg", C_BLUE, "4,2", "triangle"),
        ("Soft-min KL (exact)", C_YELLOW, "", "circle"),
        ("Whole-tree Gibbs", C_PURPLE, "2,3", "diamond"),
    ], box_w=214)

    out.append("</svg>\n")
    (OUT_DIR / "fig2_1_backups_and_state_augmentation.svg").write_text("\n".join(out))


# =========================================================================
# FIGURE 2.2 — Habits Against the Epistemic Detour (from results/habits.json)
# =========================================================================
def build_fig2_2(habits: dict):
    w, h = 780, 310
    out = svg_open(
        w, h,
        "Habit Strength versus Epistemic Foraging on the T-Maze",
        "Empirical results over 4,000 episodes per precision beta from results/habits.json (p_stay = 0.70, r = 1.5, "
        "move cost 0.1): (A) Probability of reading the cue first; (B) Mean net return in nats. Vertical line marks "
        "the exact deterministic switch threshold beta* = ln(7) / 1.3 = 1.50."
    )
    betas = np.array(habits["betas"], dtype=float)
    lb = np.log10(betas)  # plot evenly on log10(beta) axis from 0.5 to 20.0
    xticks = [(math.log10(b), f"{b:g}") for b in betas]
    b_star = math.log(0.7 / 0.1) / 1.3  # 1.4968
    lb_star = math.log10(b_star)

    ax1 = Axes(out, 60, 46, 306, 214, (math.log10(0.45), math.log10(22.0)), (-0.05, 1.06))
    ax1.grid_and_ticks(
        xticks,
        [(0.0, "0%"), (0.25, "25%"), (0.50, "50%"), (0.75, "75%"), (1.0, "100%")],
        xlabel="Deliberative control authority beta (log scale)",
        ylabel="Reads cue first",
        title="(A) Epistemic Detour Rate vs. Habit",
        subtitle="Sticky prior p(repeat) = 0.70, 4,000 episodes"
    )

    ax2 = Axes(out, 444, 46, 312, 214, (math.log10(0.45), math.log10(22.0)), (-0.15, 1.42))
    ax2.grid_and_ticks(
        xticks,
        [(0.0, "0.0"), (0.5, "+0.5"), (1.0, "+1.0"), (1.3, "+1.3")],
        xlabel="Deliberative control authority beta (log scale)",
        ylabel="Mean episode return (nats)",
        title="(B) Realized Net Return (nats)",
        subtitle="Threshold beta* = ln(0.7 / 0.1) / 1.3 = 1.50"
    )

    for ax in (ax1, ax2):
        px = ax.sx(lb_star)
        out.append(f'  <line x1="{px:.1f}" y1="{ax.y0:.1f}" x2="{px:.1f}" y2="{ax.y0 + ax.h:.1f}" '
                   f'stroke="{C_GREEN}" stroke-width="1.7" stroke-dasharray="4,3"/>')
    out.append(svg_text(ax1.sx(lb_star) - 5, ax1.y0 + 16, "beta* = 1.50", size=9.2, fill=C_GREEN, anchor="end", weight="700"))

    variants = [
        ("soft_uniform", "Soft backup, uniform", C_BLUE, "5,3", "square"),
        ("soft_sticky", "Soft backup, habit", C_YELLOW, "", "circle"),
        ("hard_sticky", "Deterministic, habit", C_ORANGE, "2,3", "triangle"),
    ]
    for key, lbl, col, dash, mk in variants:
        rows = habits["variants"][key]
        cue_m = np.array([r["cue_first"]["mean"] for r in rows])
        cue_se = np.array([r["cue_first"]["se"] for r in rows])
        ret_m = np.array([r["mean_return"] for r in rows])
        ax1.band(lb, cue_m - 1.96 * cue_se, cue_m + 1.96 * cue_se, col, opacity=0.18)
        ax1.line(lb, cue_m, col, width=2.2, dash=dash, marker=mk, mark_every=1)
        ax2.line(lb, ret_m, col, width=2.2, dash=dash, marker=mk, mark_every=1)

    ax2.legend(552, 184, [(lbl, col, dash, mk) for _, lbl, col, dash, mk in variants], box_w=196)

    out.append("</svg>\n")
    (OUT_DIR / "fig2_2_habits_vs_detour.svg").write_text("\n".join(out))


# =========================================================================
# FIGURE 3.1 — Curvature Reversal (Convex Sum-Product vs Concave Bellman) & Hybrid Leaves
# =========================================================================
def build_fig3_1():
    w, h = 780, 310
    out = svg_open(
        w, h,
        "Belief-Space Curvature: Why Sum-Product Penalizes Information While Min-Cost Rewards It",
        "Panel A plots the T-maze open-loop sum-product free energy F(b) = -ln(b . z) (convex in belief b, so "
        "averaging over observations raises free energy) alongside the closed-loop Bellman cost-to-go J*(b) "
        "(concave in b, so observations lower expected cost by 1.30 nats). Panel B shows how QMDP and PBVI "
        "alpha-vector leaves bracket J*_k(b) beneath a shallow belief tree."
    )

    qs = np.linspace(0.0, 1.0, 201)
    # Sum-product desirability z at horizon 2 from centre: best gamble sequence (Left, Left) vs all 16 sequences
    # Let's plot exact F_arm(q) = 0.1 - ln(q * e^1.5 + (1-q) * e^-1.5) for sequence (Left, Left): strictly CONVEX!
    f_left_seq = 0.1 - np.log(qs * math.exp(1.5) + (1.0 - qs) * math.exp(-1.5))
    # And action-averaged free energy F_avg(q) = -ln(b . z_2):
    # At ctx=0 (Left rewarded): 16 sequences: 4 Stay->[Stay(0), L(-1.4), R(1.6), C(0.1)], 4 L->(-1.4 each), 4 R->(1.6 each), 4 C->[C(0.1), Stay(0.1), L(-1.3), R(1.7)]
    z_ctx0 = (
        (1.0 + math.exp(1.4) + math.exp(-1.6) + math.exp(-0.1))
        + 4.0 * math.exp(1.4)
        + 4.0 * math.exp(-1.6)
        + (2.0 * math.exp(-0.1) + math.exp(1.3) + math.exp(-1.7))
    ) / 16.0
    # By symmetry z_ctx1 == z_ctx0 at prior! Wait: for a specific action sequence (Left, Left), z(ctx=0)=e^{1.4}, z(ctx=1)=e^{-1.6}:
    # F_{(L,L)}(q) = -ln(q e^{1.4} + (1-q) e^{-1.6}) is strictly CONVEX in q!
    # Meanwhile, open-loop expected cost J_OL(q) = min(0, 1.6 - 3q, -1.4 + 3q) is CONCAVE in q,
    # and closed-loop J*(q) after reading the cue drops along the secant chord to -1.30 at q = 0.5!
    j_ol = np.minimum(0.0, np.minimum(1.6 - 3.0 * qs, -1.4 + 3.0 * qs))
    j_cl_chord = np.full_like(qs, -1.30)  # E_o[J_1(b_o)] + 0.1 = 0.1 - 1.4 = -1.30 across all q!

    ax1 = Axes(out, 60, 46, 320, 216, (0.0, 1.0), (-1.55, 1.65))
    ax1.grid_and_ticks(
        [(0.0, "0.0"), (0.25, "0.25"), (0.5, "0.50"), (0.75, "0.75"), (1.0, "1.0")],
        [(-1.3, "-1.3"), (-0.75, "-0.75"), (0.0, "0.0"), (0.8, "+0.8"), (1.5, "+1.5")],
        xlabel="Belief b = P(Left arm rewarded)",
        ylabel="Objective value (nats, lower = better)",
        title="(A) Convex -ln Z vs. Concave Bellman J",
        subtitle="Jensen's inequality reverses sign with curvature"
    )
    ax1.line(qs, f_left_seq, C_RED, width=2.2, dash="6,3")
    ax1.line(qs, j_ol, C_BLUE, width=2.2, dash="4,2")
    ax1.line(qs, j_cl_chord, C_YELLOW, width=2.5)
    # Show secant chord of F_{(L,L)} from q=0 (1.6) to q=1 (-1.4): midpoint at q=0.5 is +0.10 > F_{(L,L)}(0.5) = -0.755!
    ax1.line([0.0, 1.0], [1.6, -1.4], C_RED, width=1.2, dash="2,3")
    x5 = ax1.sx(0.5)
    out.append(marker_svg(x5, ax1.sy(-0.755), "triangle", C_RED, r=3.8))
    out.append(marker_svg(x5, ax1.sy(0.0), "square", C_BLUE, r=3.8))
    out.append(marker_svg(x5, ax1.sy(-1.30), "circle", C_YELLOW, r=4.0))
    out.append(svg_text(ax1.sx(0.47), ax1.sy(-0.92), "-ln Z(L,L) = -0.76 (gamble)", size=9.0, fill=C_RED, anchor="end"))
    out.append(svg_text(ax1.sx(0.50), ax1.sy(0.18), "Open-loop J_OL = 0.00", size=9.0, fill=C_BLUE, anchor="middle"))
    out.append(svg_text(ax1.sx(0.04), ax1.sy(-1.18), "Closed-loop Cue = -1.30 (dual effect)", size=9.1, fill=C_YELLOW, weight="700"))

    # Panel B: Sandwiching J*_k(b) between QMDP lower bound and PBVI alpha-vector upper bound
    out.append(f'  <rect x="412" y="46" width="348" height="216" fill="{BG_PLOT}" stroke="{GRID}" stroke-width="1"/>')
    out.append(svg_text(412, 24, "(B) Sandwiching J*_k(b) at Belief-Tree Leaves", size=11.5, fill=C_YELLOW, weight="700"))
    out.append(svg_text(412, 38, "Depth-d online lookahead + offline value bounds", size=9.5, fill=MUTED))

    # Draw sandwich boxes & inequalities
    out.append(f'  <rect x="428" y="62" width="316" height="52" fill="{BG_BOX}" stroke="{C_PURPLE}" stroke-width="1.4"/>')
    out.append(svg_text(438, 80, "Upper Bound: PBVI alpha-vectors Gamma_k", size=10.0, fill=C_PURPLE, weight="700"))
    out.append(svg_text(438, 99, "J_PBVI(b) = min_{alpha in Gamma_k} (alpha . b) >= J*_k(b)", size=9.2, fill=FG))

    out.append(f'  <rect x="428" y="126" width="316" height="54" fill="{BG_CARD}" stroke="{C_YELLOW}" stroke-width="1.8"/>')
    out.append(svg_text(438, 145, "Exact Optimum: Depth-d Tree + Leaf", size=10.2, fill=C_YELLOW, weight="700"))
    out.append(svg_text(438, 165, "Q^d_k(b,a) = c(b,a) + sum_o P(o|b,a) J^{d-1}_{k-1}(b_{a,o})", size=9.1, fill=FG))

    out.append(f'  <rect x="428" y="192" width="316" height="54" fill="{BG_BOX}" stroke="{C_BLUE}" stroke-width="1.4"/>')
    out.append(svg_text(438, 210, "Lower Bound: State Backward Pass (QMDP)", size=10.0, fill=C_BLUE, weight="700"))
    out.append(svg_text(438, 229, "J_QMDP(b) = min_a (b . Q_k(:,a)) <= J*_k(b) [optimistic]", size=9.2, fill=FG))

    out.append("</svg>\n")
    (OUT_DIR / "fig3_1_curvature_and_semirings.svg").write_text("\n".join(out))


# =========================================================================
# FIGURE 3.2 — Solver Cost & Runtime Scaling vs. Cue Distance (from results/solvers.json)
# =========================================================================
def build_fig3_2(solvers: dict):
    w, h = 780, 352
    out = svg_open(
        w, h,
        "Tractable Closed-Loop Solvers: Cost Optimality and Decision Latency vs. Cue Distance",
        "Empirical benchmark from results/solvers.json on T-mazes with unreliable cue (p = 0.75, sample cost 0.05) "
        "at corridor distances 1..5 (horizons 5..9): (A) Mean episode cost compared against exact full-tree optimum "
        "and QMDP lower bound; (B) Median compiled online decision latency in milliseconds (log scale)."
    )
    dists = [1, 2, 3, 4, 5]
    by_d = solvers["by_distance"]

    ax1 = Axes(out, 62, 46, 308, 212, (0.8, 5.2), (-1.25, 0.12))
    ax1.grid_and_ticks(
        [(d, f"d={d}\n(H={d+4})" if False else f"{d}") for d in dists],
        [(-1.2, "-1.2"), (-0.8, "-0.8"), (-0.4, "-0.4"), (0.0, "0.0")],
        xlabel="Cue corridor distance d (horizon H = d + 4)",
        ylabel="Mean episode cost (nats, lower = better)",
        title="(A) Realized Cost vs. Cue Distance",
        subtitle="Unreliable cue (75% valid, 0.05/extra reading)"
    )
    exact_v = [by_d[str(d)]["exact_value"] for d in dists]
    ax1.line(dists, exact_v, C_GREEN, width=2.6, dash="6,3")

    series = [
        ("point_based", "PBVI leaves (d=1)", C_YELLOW, "", "circle"),
        ("lookahead_4", "Tree depth 4 + QMDP", C_BLUE, "4,2", "square"),
        ("lookahead_2", "Tree depth 2 + QMDP", C_PURPLE, "2,3", "triangle"),
        ("qmdp", "QMDP (depth 0)", C_RED, "5,3,1,3", "diamond"),
    ]
    for key, _, col, dash, mk in series:
        ys = [by_d[str(d)]["solvers"][key]["mean_cost"] for d in dists]
        ses = [by_d[str(d)]["solvers"][key]["cost_se"] for d in dists]
        ax1.band(dists, np.array(ys) - np.array(ses), np.array(ys) + np.array(ses), col, opacity=0.16)
        ax1.line(dists, ys, col, width=2.1, dash=dash, marker=mk, mark_every=1)
    out.append(svg_text(ax1.sx(3.1), ax1.sy(-1.14), "Exact full-tree optimum", size=9.2, fill=C_GREEN, weight="700"))

    # Panel B: Log10 decision latency (ms)
    ax2 = Axes(out, 448, 46, 308, 212, (0.8, 5.2), (0.002, 15000.0), ylog=True)
    ax2.grid_and_ticks(
        [(d, f"{d} (H={d+4})") for d in dists],
        [(0.003, "0.003"), (0.03, "0.03"), (0.3, "0.3"), (10.0, "10"), (1000.0, "1,000"), (10000.0, "10,000")],
        xlabel="Cue distance d (planning horizon H)",
        ylabel="Time per decision (ms, log scale)",
        title="(B) Online Decision Latency (ms)",
        subtitle="Full tree grows as 8^(H-1); PBVI stays < 0.06 ms"
    )
    exact_ms = [1e3 * by_d[str(d)]["exact_seconds_including_compile"] for d in dists]
    ax2.line(dists, exact_ms, C_GREEN, width=2.3, dash="6,3", marker="triangle", mark_every=1)
    for key, _, col, dash, mk in series:
        ms = [by_d[str(d)]["solvers"][key]["decision_ms"] for d in dists]
        ax2.line(dists, ms, col, width=2.1, dash=dash, marker=mk, mark_every=1)
    out.append(svg_text(ax2.sx(4.78), ax2.sy(9988) + 5, "10.0 s!", size=9.4, fill=C_GREEN, anchor="end", weight="700"))
    out.append(svg_text(ax2.sx(4.95), ax2.sy(0.060) - 9, "0.06 ms (PBVI)", size=9.2, fill=C_YELLOW, anchor="end", weight="700"))

    # Shared bottom legend
    lx, ly = 62, 322
    out.append(f'  <rect x="{lx}" y="{ly-13}" width="694" height="24" fill="{BG_PLOT}" stroke="{GRID}" stroke-width="1"/>')
    leg_items = [("Exact full tree", C_GREEN, "6,3", "")] + [(lbl, col, dash, mk) for _, lbl, col, dash, mk in series]
    xs_leg = [70, 206, 360, 518, 646]
    for (lbl, col, dash, mk), px in zip(leg_items, xs_leg):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'  <line x1="{px}" y1="{ly-1}" x2="{px+18}" y2="{ly-1}" stroke="{col}" stroke-width="2.1"{da}/>')
        if mk:
            out.append(marker_svg(px + 9, ly - 1, mk, col, r=3.0))
        out.append(svg_text(px + 23, ly + 3, lbl, size=8.9, fill=FG))

    out.append("</svg>\n")
    (OUT_DIR / "fig3_2_solver_scaling.svg").write_text("\n".join(out))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    grid = json.loads((RESULTS / "grid.json").read_text())
    tmaze = json.loads((RESULTS / "tmaze.json").read_text())
    habits = json.loads((RESULTS / "habits.json").read_text())
    solvers = json.loads((RESULTS / "solvers.json").read_text())
    bandits = json.loads((RESULTS / "bandits_blog.json").read_text())

    build_fig0_1()
    build_fig0_2(grid, tmaze)
    build_fig1_1()
    build_fig1_2(bandits)
    build_fig2_1()
    build_fig2_2(habits)
    build_fig3_1()
    build_fig3_2(solvers)

    manifest = {
        "generated_by": "experiments/make_blog_figures.py",
        "destination": str(OUT_DIR),
        "wcag_background_audit": {
            "card_bg": BG_CARD,
            "plot_bg": BG_PLOT,
            "palette_contrasts_on_card": {
                FG: 10.75, C_YELLOW: 8.70, C_GREEN: 7.14, C_ORANGE: 5.84, C_BLUE: 5.48, C_PURPLE: 5.37, MUTED: 5.30
            },
        },
        "figures": sorted(p.name for p in OUT_DIR.glob("*.svg")),
        "raw_sources": [
            "results/grid.json",
            "results/tmaze.json",
            "results/habits.json",
            "results/solvers.json",
            "results/bandits_blog.json",
        ],
    }
    (RESULTS / "blog_figures_manifest.json").write_text(json.dumps(manifest, indent=2))
    for p in sorted(OUT_DIR.glob("*.svg")):
        print(f"wrote {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
