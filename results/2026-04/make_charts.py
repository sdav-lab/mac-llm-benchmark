#!/usr/bin/env python3
"""Rebuild the images in charts/ from data/. Needs matplotlib.

usage: python3 make_charts.py [chart name ...]
"""

import csv
import json
import statistics as st
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch, Rectangle

HERE = Path(__file__).resolve().parent
E2B, B26, INK, SOFT, RULE = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
HAVE = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update(
    {
        "font.family": [n for n in ("Inter", "Helvetica Neue", "Arial", "DejaVu Sans") if n in HAVE][:1],
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": SOFT,
        "xtick.color": SOFT,
        "ytick.color": SOFT,
        "axes.edgecolor": RULE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "figure.dpi": 200,
    }
)


def load(name):
    with open(HERE / "data" / name) as f:
        return list(csv.DictReader(f))


RUNS = {n: load(f"{n}_attempts.csv") for n in ("mini_e2b", "studio1_e2b", "studio2_e2b", "studio2_26b")}
for rows in RUNS.values():
    for r in rows:
        r["dur"] = float(r["dur"])
        r["at"] = datetime.fromisoformat(r["started"].replace("Z", "+00:00")).timestamp()
CAP = 327680  # Ollama's hard stop here: 10 x the 32,768-token context
CAPPED = {
    n: [r for r in rows if r["dur"] > {"mini_e2b": 5000, "studio2_26b": 5300}.get(n, 3000)]
    for n, rows in RUNS.items()
}


def fig(title, sub, h=4.2, w=8, axes=1, **kw):
    f, ax = plt.subplots(1, axes, figsize=(w, h), **kw)
    f.text(0.02, 1 - 0.22 / h, title, size=14, weight="bold", va="top")
    f.text(0.02, 1 - 0.53 / h, sub, size=10.5, color=SOFT, va="top")
    return f, ax


def save(f, name, h, left=0.1, bottom=0.13, right=0.97, **kw):
    f.subplots_adjust(top=1 - 1.0 / h, left=left, bottom=bottom, right=right, **kw)
    f.savefig(HERE / "charts" / name, facecolor="white")
    plt.close(f)
    print(name)


def bars(ax, names, vals, colors, fmt, top):
    y = range(len(vals))[::-1]
    ax.barh(y, vals, height=0.55, color=colors)
    ax.set_yticks(y, names, color=INK)
    ax.set_xlim(0, top)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    for i, v in zip(y, vals):
        ax.text(v + top * 0.012, i, fmt(v), va="center")


NAMES = ["Mac mini (M4), e2b", "Studio 1 (M4 Max), e2b", "Studio 2 (M4 Max), e2b", "Studio 2 (M4 Max), 26b"]
COL = [E2B] * 3 + [B26]


def speed():
    v = [CAP / st.median(r["dur"] for r in CAPPED[n]) for n in RUNS]
    f, ax = fig(
        "The Mac Studios generated text about 3 times as fast as the mini",
        "Tokens per second, from attempts that reached the output limit (2, 7, 2 and 113 attempts)",
        3.4,
    )
    bars(ax, NAMES, v, COL, lambda x: f"{x:.0f}", 112)
    save(f, "speed.png", 3.4, 0.25, 0.04)


def per_task():
    m = {n: defaultdict(list) for n in ("mini_e2b", "studio1_e2b")}
    for n in m:
        for r in RUNS[n]:
            m[n][r["case"]].append(r["dur"])
    x = [st.median(m["studio1_e2b"][c]) for c in m["mini_e2b"]]
    y = [st.median(v) for v in m["mini_e2b"].values()]
    f, ax = fig(
        "Every one of the 120 tasks took longer on the mini",
        "Median seconds per task, gemma4:e2b. Each dot is one ARC-AGI-2 task",
        5,
        7,
    )
    ax.plot([0, 110], [0, 330], color=SOFT, lw=1.5, ls=(0, (6, 4)))
    ax.text(103, 318, "3 times as long", ha="right", color=SOFT)
    ax.scatter(x, y, s=42, color=E2B, edgecolor="white", lw=1)
    ax.set(xlim=(0, 110), ylim=(0, 340), xlabel="Studio 1 (M4 Max), seconds", ylabel="Mac mini (M4), seconds")
    ax.grid(color=RULE, lw=0.8)
    ax.set_axisbelow(True)
    save(f, "per_task.png", 5, 0.12, 0.12)


def progress():
    f, ax = fig(
        "The mini slept through most of its six weeks", "Task attempts completed since each run began", 4.4
    )
    for n, lab, dy in (
        ("studio1_e2b", "Studio 1, e2b: 23,769", 0),
        ("mini_e2b", "Mac mini, e2b: 1,421", 1000),
        ("studio2_26b", "Studio 2, 26b: 1,776", 0),
        ("studio2_e2b", "Studio 2, e2b: 1,917", 900),
    ):
        t = sorted(r["at"] + r["dur"] for r in RUNS[n])
        d = [(x - RUNS[n][0]["at"]) / 86400 for x in t]
        ax.plot(d, range(1, len(d) + 1), color=B26 if "26b" in n else E2B, lw=2, solid_capstyle="round")
        ax.plot(d[-1], len(d), "o", ms=7, color=B26 if "26b" in n else E2B, mec="white", mew=1.5)
        ax.text(
            d[-1] + {"mini_e2b": 0, "studio2_e2b": 1.2}.get(n, 0.7),
            len(d) + dy,
            lab,
            ha={"mini_e2b": "right"}.get(n, "left"),
            va="center",
        )
    ax.set(xlim=(0, 45), ylim=(0, 26000), xlabel="Days since start")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.grid(axis="y", color=RULE, lw=0.8)
    ax.set_axisbelow(True)
    save(f, "progress.png", 4.4)


def stability():
    p = defaultdict(list)
    for r in RUNS["studio1_e2b"]:
        p[int(r["loop"])].append(
            (float(r["chars_think"]) + float(r["chars_answer"])) / (r["dur"] - float(r["ttft"]))
        )
    p = {k: st.median(v) for k, v in p.items() if len(v) == 120}
    print("  pass medians", round(min(p.values()), 1), round(max(p.values()), 1), len(p))
    f, ax = fig(
        "Studio 1 held its speed for 15 days",
        "Median characters per second after first output, for each full pass through the 120 tasks",
        3.6,
    )
    ax.plot(list(p), list(p.values()), color=E2B, lw=2)
    ax.set(xlim=(1, 198), ylim=(0, 270), xlabel="Pass")
    ax.set_xticks([1, 50, 100, 150, 198])
    ax.grid(axis="y", color=RULE, lw=0.8)
    save(f, "stability.png", 3.6, 0.08, 0.16)


def near_misses():
    g = [r for r in load("grids.csv") if r["shape_ok"] == "1" and r["copy_acc"]]
    f, ax = fig(
        "Close-looking answers scored worse than copying the puzzle",
        "Average share of cells correct, on answers with the right size where the output is as big as the input",
        3.5,
    )
    for y, lab, runs, c in (
        (1, "gemma4:e2b", ("mini_e2b", "studio1_e2b", "studio2_e2b"), E2B),
        (0, "gemma4:26b", ("studio2_26b",), B26),
    ):
        q = [r for r in g if r["run"] in runs]
        m, k = (100 * st.mean(float(r[x]) for r in q) for x in ("cell_acc", "copy_acc"))
        print("  ", lab, len(q), round(m, 1), round(k, 1))
        ax.plot([m, k], [y, y], color=RULE, lw=4, zorder=1)
        ax.scatter([m], [y], s=110, color=c, zorder=2)
        ax.scatter([k], [y], s=110, facecolor="white", edgecolor=INK, lw=1.8, zorder=2)
        ax.text(m, y + 0.2, f"{m:.0f}%", ha="center")
        ax.text(k, y + 0.2, f"{k:.0f}%", ha="center")
    ax.scatter([], [], s=80, color=SOFT, label="Model's answer (filled)")
    ax.scatter([], [], s=80, facecolor="white", edgecolor=INK, lw=1.8, label="Input copied unchanged (open)")
    ax.set_yticks([1, 0], ["gemma4:e2b", "gemma4:26b"], color=INK)
    ax.set(xlim=(50, 100), ylim=(-0.5, 1.6))
    ax.set_xticks(range(50, 101, 10), [f"{v}%" for v in range(50, 101, 10)])
    ax.grid(axis="x", color=RULE, lw=0.8)
    ax.set_axisbelow(True)
    f.legend(loc="lower left", bbox_to_anchor=(0.14, 0), ncol=2, frameon=False)
    save(f, "near_misses.png", 3.5, 0.16, 0.24)


def puzzle():
    d = json.load(open(HERE / "data/example_2ba387bc.json"))
    cm = ListedColormap(
        "#000000 #0074D9 #FF4136 #2ECC40 #FFDC00 #AAAAAA #F012BE #FF851B #7FDBFF #870C25".split()
    )
    f, axs = fig(
        "The one task gemma4:26b solved",
        "ARC-AGI-2 task 2ba387bc. Both answers are from the first pass on Studio 2. 26b solved it in 6 of 15 tries, e2b in none",
        4.6,
        11,
        6,
        gridspec_kw={"wspace": 0.25},
    )
    for ax, (k, t) in zip(
        axs,
        (
            ("train_input", "Example input"),
            ("train_output", "Example output"),
            ("test_input", "Test input"),
            ("expected", "Correct answer"),
            ("gemma4_e2b_pass1", "e2b answer: wrong"),
            ("gemma4_26b_pass1", "26b answer: correct"),
        ),
    ):
        g = d[k]
        ax.pcolormesh(g, cmap=cm, vmin=-0.5, vmax=9.5, edgecolor="#555555", lw=0.4)
        ax.set(xlim=(0, len(g[0])), ylim=(len(g), 0), aspect="equal", xticks=[], yticks=[], title=t)
        ax.title.set_size(11)
        ax.set_anchor("N")
        for s in ax.spines.values():
            s.set_visible(False)
    f.subplots_adjust(top=0.74, left=0.02, right=0.98, bottom=0.03, wspace=0.12)
    f.savefig(HERE / "charts/puzzle.png", facecolor="white")
    print("puzzle.png")


ARC = ListedColormap(
    "#000000 #0074D9 #FF4136 #2ECC40 #FFDC00 #AAAAAA #F012BE #FF851B #7FDBFF #870C25".split()
)
MONO = {"family": "DejaVu Sans Mono"}


def done(f, name):
    f.savefig(HERE / "charts" / name, facecolor="white")
    plt.close(f)
    print(name)


def grid(ax, g, lw=0.4):
    ax.pcolormesh(np.array(g), cmap=ARC, vmin=-0.5, vmax=9.5, edgecolor="#555555", lw=lw)
    ax.set(xlim=(0, len(g[0])), ylim=(len(g), 0), aspect="equal", xticks=[], yticks=[])
    for s in ax.spines.values():
        s.set_visible(False)


def outcome(r, limit):
    if r["solved"] == "1":
        return 0
    if r["dur"] > limit:
        return 4
    if not r["parsed"]:
        return 3
    return 1 if r["grids_shape_ok"] == r["tests"] else 2


def grader():
    d = json.load(open(HERE / "data/example_2ba387bc.json"))
    g = d["expected"]
    f = plt.figure(figsize=(11, 4.9))
    f.text(0.02, 0.955, "How a right answer scored zero", size=15, weight="bold", va="top")
    f.text(
        0.02,
        0.885,
        "gemma4:26b solved this puzzle on its first pass. Two faults hid it.",
        size=11,
        color=SOFT,
        va="top",
    )
    for x, t, s in (
        (0.02, "1. Ollama garbled the log", "Its line wrap printed part of long rows twice"),
        (0.44, "2. The grader kept one row", "It took the last JSON list it could read"),
        (0.70, "3. One row is not the answer", "It can never equal the full grid, so all scored 0"),
    ):
        f.text(x, 0.78, t, size=12, weight="bold", va="top")
        f.text(x, 0.715, s, size=9.5, color=SOFT, va="top")
    rows = [
        ("[[4,4,4,4,6,6,6,6],[4,0,0,4,6,6,6,6],", 0),
        ("[4,0,0,4,6,6,6,6],[4,4,4,4,6,6,6,6],", 0),
        ("[[4,4,4,4,6,6,6,6],[4,0,0,4,6,6,6,6],", 1),
        ("[4,0,0,4,6,6,6,6],[4,4,4,4,6,6,6,6],", 1),
        ("[2,2,2,2,7,7,7,7],[2,0,0,2,7,7,7,7],", 0),
        ("...", 0),
    ]
    for i, (t, dup) in enumerate(rows):
        f.text(
            0.02,
            0.60 - i * 0.065,
            t,
            size=9.5,
            va="center",
            bbox=dict(facecolor="#fde3d3", edgecolor="none", pad=2.5) if dup else None,
            **MONO,
        )
    f.text(0.02, 0.60 - 6.2 * 0.065, "Shaded: printed a second time", size=9.5, color=SOFT, va="center")
    a = f.add_axes([0.44, 0.46, 0.19, 0.1])
    grid(a, [g[-1]])
    f.text(0.44, 0.40, "[0,0,0,0,8,8,8,8]", size=9.5, **MONO)
    f.text(0.665, 0.505, "≠", size=30, ha="center", va="center")
    b = f.add_axes([0.70, 0.06, 0.24, 0.58])
    grid(b, g)
    b.set_anchor("W")
    done(f, "grader.png")


def outcomes():
    names = ["Solved", "Right size, wrong cells", "Wrong size", "No readable answer", "Hit the output limit"]
    cols = ["#0e3d7e", "#84b9f3", "#e2e4e7", "#6b7076", B26]
    f, axs = fig(
        "Every attempt at every puzzle, 15 passes per model",
        "Each column is one of 120 puzzles and each square is one attempt. Columns are ordered by how often 26b got the size right",
        5.4,
        12,
        1,
    )
    axs.remove()
    order = None
    for k, (n, lab, lim, y) in enumerate(
        (("studio2_26b", "gemma4:26b", 5300, 0.5), ("studio2_e2b", "gemma4:e2b", 3000, 0.13))
    ):
        M = np.full((15, 120), np.nan)
        t = defaultdict(dict)
        for r in RUNS[n]:
            if int(r["loop"]) <= 15:
                t[r["case"]][int(r["loop"])] = outcome(r, lim)
        order = order or sorted(
            t,
            key=lambda c: -sum(v in (0, 1) for v in t[c].values()) - 100 * any(v == 0 for v in t[c].values()),
        )
        for j, c in enumerate(order):
            for p, v in t[c].items():
                M[p - 1, j] = v
        ax = f.add_axes([0.085, y, 0.9, 0.29])
        ax.pcolormesh(
            np.ma.masked_invalid(M), cmap=ListedColormap(cols), vmin=-0.5, vmax=4.5, edgecolor="white", lw=0.9
        )
        ax.set(xlim=(0, 120), ylim=(15, 0), xticks=[], yticks=[0.5, 14.5], yticklabels=["Pass 1", "Pass 15"])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(lab, loc="left", size=11.5, weight="bold")
        print("  ", lab, {names[i]: int((M == i).sum()) for i in range(5)})
    f.legend(
        handles=[Patch(color=c, label=x) for c, x in zip(cols, names)],
        loc="lower left",
        bbox_to_anchor=(0.075, 0.01),
        ncol=5,
        frameon=False,
    )
    done(f, "outcomes.png")


def tries():
    A = json.load(open(HERE / "data/answers_2ba387bc.json"))
    f = plt.figure(figsize=(12, 5.4))
    f.text(0.02, 0.96, "Fifteen tries at the same puzzle", size=15, weight="bold", va="top")
    f.text(
        0.02,
        0.893,
        "Puzzle 2ba387bc on Studio 2. The models answer differently each time they are asked",
        size=11,
        color=SOFT,
        va="top",
    )
    for k, (n, lab) in enumerate((("studio2_26b", "gemma4:26b"), ("studio2_e2b", "gemma4:e2b"))):
        y = 0.44 - k * 0.40
        a = [o for o in A if o["run"] == n][:15]
        f.text(
            0.02, y + 0.345, f"{lab}: {sum(o['solved'] for o in a)} of 15 correct", size=11.5, weight="bold"
        )
        for i, o in enumerate(a):
            ax = f.add_axes([0.02 + i * 0.0645, y + 0.05, 0.056, 0.27])
            g = o["grids"][0] if o["grids"] else None
            if g and len({len(r) for r in g}) == 1:
                grid(ax, g, 0.3)
                ax.set_anchor("N")
            else:
                ax.axis("off")
                ax.text(
                    0.5,
                    0.8,
                    "No usable\nanswer",
                    ha="center",
                    va="top",
                    size=8,
                    color=SOFT,
                    transform=ax.transAxes,
                )
            f.text(
                0.048 + i * 0.0645,
                y + 0.02,
                (
                    "✓ correct"
                    if o["solved"]
                    else (
                        f"{i + 1} (first of {len(o['grids'])})"
                        if o["grids"] and len(o["grids"]) > 1
                        else f"{i + 1}"
                    )
                ),
                ha="center",
                size=8.5,
                color=INK if o["solved"] else SOFT,
                weight="bold" if o["solved"] else "normal",
            )
    done(f, "tries.png")


def reasoning_length():
    v = sorted(
        (float(r["chars_think"]), r["grids_shape_ok"] == r["tests"])
        for r in RUNS["studio2_26b"]
        if r["dur"] <= 5300
    )
    n = len(v)
    q = [v[n * i // 5 : n * (i + 1) // 5] for i in range(5)]
    f, ax = fig(
        "Longer reasoning went with worse answers",
        "gemma4:26b, share of attempts with every grid the right size. Attempts that hit the limit are left out.\nPart of the gap is harder puzzles. On the same puzzle, the shorter half scored 53% and the longer half 47%.",
        4,
        8.6,
    )
    y = [100 * st.mean(x for _, x in b) for b in q]
    ax.bar(range(5), y, width=0.42, color=B26)
    for i, a in enumerate(y):
        ax.text(i, a + 1.5, f"{a:.0f}%", ha="center")
    ax.set_xticks(
        range(5),
        [
            f"{lab}\n{b[0][0] / 1000:.0f}K to {b[-1][0] / 1000:.0f}K"
            for lab, b in zip(("Shortest fifth", "Second", "Middle", "Fourth", "Longest fifth"), q)
        ],
    )
    ax.set_ylim(0, 68)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Characters of reasoning")
    f.subplots_adjust(top=0.74, bottom=0.23, left=0.04, right=0.97)
    done(f, "reasoning_length.png")


def sleep():
    M = np.full((44, 24), np.nan)
    d0 = datetime(2026, 4, 15)
    for r in load("mini_awake.csv"):
        t = datetime.strptime(r["local_hour"], "%Y-%m-%dT%H")
        M[(t.date() - d0.date()).days, t.hour] = int(r["log_entries"]) * 5 / 60
    print("   median awake min/h", np.nanmedian(M), "max", np.nanmax(M))
    f, ax = fig(
        "When the Mac mini was awake",
        "Minutes awake in each hour, April 15 to May 28, US Eastern time",
        5.2,
        9.5,
    )
    cm = LinearSegmentedColormap.from_list("b", ["#eef5fd", "#84b9f3", "#257de0", "#0e3d7e"])
    p = ax.pcolormesh(
        np.arange(45),
        np.arange(25),
        np.ma.masked_invalid(M.T),
        cmap=cm,
        vmin=0,
        vmax=40,
        edgecolor="white",
        lw=0.8,
    )
    ax.set(ylim=(24, 0))
    ax.set_yticks([0, 6, 12, 18], ["midnight", "6 am", "noon", "6 pm"])
    ax.set_xticks(
        [0.5, 7.5, 14.5, 21.5, 28.5, 35.5, 42.5],
        ["Apr 15", "Apr 22", "Apr 29", "May 6", "May 13", "May 20", "May 27"],
    )
    for s in ax.spines.values():
        s.set_visible(False)
    f.subplots_adjust(top=0.8, bottom=0.08, left=0.09, right=1.02)
    b = f.colorbar(p, ax=ax, pad=0.015, aspect=30)
    b.outline.set_visible(False)
    b.set_label("Minutes awake per hour")
    done(f, "sleep.png")


def durations():
    f, axs = fig(
        "Most answers took minutes. 113 ran for 90",
        "Number of attempts by how long each took, both models on Studio 2",
        4.8,
        8.6,
        1,
    )
    axs.remove()
    e = np.logspace(np.log10(15), np.log10(6000), 46)
    for (n, lab, c), y in zip(
        (("studio2_e2b", "gemma4:e2b", E2B), ("studio2_26b", "gemma4:26b", B26)), (0.47, 0.12)
    ):
        ax = f.add_axes([0.03, y, 0.94, 0.27])
        h, _ = np.histogram([r["dur"] for r in RUNS[n]], e)
        ax.bar(e[:-1], h, width=np.diff(e) * 0.88, align="edge", color=c)
        ax.set_xscale("log")
        ax.set(xlim=(15, 6500), yticks=[])
        ax.spines["left"].set_visible(False)
        ax.minorticks_off()
        ax.set_xticks(
            [30, 60, 300, 900, 3600],
            ["30 s", "1 min", "5 min", "15 min", "1 hour"] if n.endswith("26b") else [""] * 5,
        )
        ax.text(16, max(h) * 0.85, lab, weight="bold")
        if n.endswith("26b"):
            ax.annotate(
                "113 attempts hit\nthe output limit",
                (5000, h[-3:].max() + 4),
                (1500, max(h) * 0.72),
                ha="center",
                arrowprops=dict(arrowstyle="-", color=SOFT, lw=1),
            )
        else:
            ax.annotate(
                "2 attempts hit the limit",
                (3400, 8),
                (1700, max(h) * 0.55),
                ha="center",
                arrowprops=dict(arrowstyle="-", color=SOFT, lw=1),
            )
    done(f, "durations.png")


def race():
    lanes = (
        ("studio1_e2b", "Studio 1 (M4 Max), gemma4:e2b", E2B),
        ("studio2_e2b", "Studio 2 (M4 Max), gemma4:e2b", E2B),
        ("mini_e2b", "Mac mini (M4), gemma4:e2b", E2B),
        ("studio2_26b", "Studio 2 (M4 Max), gemma4:26b", B26),
    )

    def typical(n):  # the real pass whose total time is the median for that run
        p = defaultdict(list)
        for r in RUNS[n]:
            p[int(r["loop"])].append(r["dur"])
        full = sorted((sum(v), k) for k, v in p.items() if len(v) == 120)
        t, k = full[len(full) // 2]
        print("  ", n, "pass", k, "hours", round(t / 3600, 2))
        return np.cumsum(p[k])

    ends = [typical(n) for n, _, _ in lanes]
    total = max(ends[0][-1], ends[1][-1])
    f = plt.figure(figsize=(8, 4.6), dpi=100)
    f.text(0.03, 0.955, "Same 120 puzzles, just under two hours", size=15, weight="bold", va="top")
    clock = f.text(0.97, 0.955, "", size=15, ha="right", va="top")
    f.text(
        0.03,
        0.885,
        "One square per puzzle attempted, right or wrong. Each lane is that run's median pass, awake time only",
        size=10,
        color=SOFT,
        va="top",
    )
    tiles, cnt = [], []
    for k, (_, lab, c) in enumerate(lanes):
        ax = f.add_axes([0.03, 0.645 - k * 0.205, 0.825, 22 / 460])
        ax.set(xlim=(0, 60), ylim=(2, 0))
        ax.axis("off")
        ax.set_title(lab, loc="left", size=10.5)
        tiles.append(
            [
                ax.add_patch(
                    Rectangle((i % 60, i // 60), 9 / 11, 9 / 11, facecolor="#e9ebee", lw=0, aa=False)
                )
                for i in range(120)
            ]
        )
        cnt.append(f.text(0.97, 0.67 - k * 0.205, "0", size=17, ha="right", va="center"))
    N = 90

    def frame(i):
        t = total * min(i, N) / N
        clock.set_text(f"{int(t // 3600)}:{int(t % 3600 // 60):02d}")
        for e, ts, tx, (_, _, c) in zip(ends, tiles, cnt, lanes):
            k = int((e <= t + 1e-6).sum())
            tx.set_text(str(k))
            [p.set_facecolor(c) for p in ts[:k]]
            if i == 0:
                [p.set_facecolor("#e9ebee") for p in ts]

    FuncAnimation(f, frame, frames=N + 25).save(HERE / "charts" / "race.gif", writer=PillowWriter(fps=12))
    print("race.gif", [int((e <= total + 1e-6).sum()) for e in ends], round(total / 60, 1), "min")
    plt.close(f)


CHARTS = (
    speed,
    per_task,
    progress,
    stability,
    near_misses,
    puzzle,
    grader,
    outcomes,
    tries,
    reasoning_length,
    sleep,
    durations,
    race,
)

if __name__ == "__main__":
    for chart in CHARTS:
        if not sys.argv[1:] or chart.__name__ in sys.argv[1:]:
            chart()
