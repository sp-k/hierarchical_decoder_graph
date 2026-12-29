"""Draw every panel of Figs. 1-4 as its own PDF in subfigures/ from the JSON files in results/.

Usage: python make_subfigures.py
Each panel has a fixed size, so make_figures.py can tile them exactly. The shared legend
of each figure is drawn as a separate file (legend_*.pdf).
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import DISTANCES, SUBFIGS, load, RESULTS

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6,
                     "axes.edgecolor": "#555555", "xtick.color": "#333333", "ytick.color": "#333333",
                     "legend.frameon": False, "lines.linewidth": 1.3})
GRID = "#e6e6e6"
LEVEL = ["#9dc8f7", "#519ced", "#257de0", "#0e3d7e"]           # levels 0-3
DIST = ["#b6d5f8", "#84b9f3", "#519ced", "#2370cd", "#0e3d7e"]  # d = 3, 5, 7, 9, (11)
MARK = ["o", "s", "^", "D", "v"]
NONE_STYLE = dict(color="#9c9c9c", ls=":")
MIP_STYLE = dict(color="#f47230", ls="--")
EXACT_STYLE = dict(color="#d1495b", ls="-.", lw=1.1, zorder=5)
PANEL = (2.3, 1.85)          # inches, every panel of Figs. 3 and 4
SMALL_PANEL = (1.75, 1.75)   # inches, every panel of Figs. 1 and 2
MARGINS = dict(left=0.24, right=0.96, bottom=0.22, top=0.86)
TIMES = [("exact", "Exact", "#0e3d7e", "o", "-"), ("l4", r"$\ell_{\max}=4$", "#519ced", "s", "-"),
         ("l6", r"$\ell_{\max}=6$", "#84b9f3", "D", "-"), ("mip", "MIP", "#f47230", "^", "--"),
         ("uf", "UF", "#8a5cc2", "v", ":"), ("bposd", "BP+OSD", "#2a9d55", "P", "-.")]


def panel(size):
    fig = plt.figure(figsize=size)
    fig.subplots_adjust(**MARGINS)
    return fig, fig.add_subplot()


def save(fig, name):
    fig.savefig(os.path.join(SUBFIGS, name))
    plt.close(fig)
    print("subfigures/" + name)


def legend(handles, name, ncol, width, rows=1):
    fig = plt.figure(figsize=(width, 0.2 + 0.16 * rows))
    fig.legend(handles=handles, loc="center", ncol=ncol, fontsize=7, handlelength=2.2, columnspacing=1.2)
    save(fig, name)


# ---- Figs. 1 and 2: small codes ---------------------------------------------------------
def small_panel(key, letter, ylabel):
    r = load(f"small_{key}.json")
    fig, ax = panel(SMALL_PANEL)
    ax.plot(r["ps"], r["rates"]["none"], **NONE_STYLE)
    for l in range(r["levels"] + 1):
        ax.plot(r["ps"], r["rates"][f"l{l}"], color=LEVEL[l], marker=MARK[l], ms=2.4)
    ax.plot(r["ps"], r["rates"]["mip"], **MIP_STYLE)
    ax.plot(r["ps"], r["rates"]["exact"], **EXACT_STYLE)
    ax.set_title(f"({letter}) {r['name']}", fontsize=8)
    ax.set_xlabel("$p$"); ax.set_xlim(0, 0.31); ax.set_xticks([0, 0.1, 0.2, 0.3]); ax.set_ylim(0, 1)
    ax.grid(color=GRID, lw=0.5)
    if ylabel: ax.set_ylabel("$p_L$")
    else: ax.set_yticklabels([])
    save(fig, f"small_{key}.pdf")


def small_legend():
    h = [Line2D([], [], **NONE_STYLE, label="None")]
    h += [Line2D([], [], color=LEVEL[l], marker=MARK[l], ms=2.4, label=f"level {l}") for l in range(4)]
    h += [Line2D([], [], **EXACT_STYLE, label="Exact"), Line2D([], [], **MIP_STYLE, label="MIP")]
    legend(h, "legend_small3.pdf", 7, 3 * SMALL_PANEL[0])           # Fig. 2 (three panels)
    legend(h, "legend_small2.pdf", 4, 2 * SMALL_PANEL[0], rows=2)   # Fig. 1 (two panels)


# ---- Figs. 3 and 4: surface and color codes ----------------------------------------------
TITLES = {"exact": "exact (= MIP)", "l4": r"$\ell_{\max}=4$", "l6": r"$\ell_{\max}=6$",
          "uf": "union-find", "bposd": "BP+OSD"}


def topo_data(family):
    ds = [d for d in DISTANCES if os.path.exists(os.path.join(RESULTS, f"{family}_d{d}.json"))]
    return {d: load(f"{family}_d{d}.json") for d in ds}


def topo_panel(family, data, key, letter):
    fig, ax = panel(PANEL)
    for i, (d, r) in enumerate(data.items()):
        ax.plot(r["ps"], r[key], color=DIST[i], marker=MARK[i], ms=2.2, lw=1.2)
    ax.set_title(f"({letter}) {TITLES[key]}", fontsize=8)
    ax.set_xlabel("$p$"); ax.set_ylabel("$p_L$"); ax.set_ylim(0, 0.47); ax.set_xticks([0.05, 0.10, 0.15])
    ax.grid(color=GRID, lw=0.5)
    save(fig, f"{family}_{key}.pdf")


def time_panel(family, letter, p="0.1"):
    T = load(f"time_{family}.json")
    ds = sorted(T, key=int); xs = [int(d) for d in ds]
    fig, ax = panel(PANEL)
    for key, lab, c, mk, ls in TIMES:
        ax.plot(xs, [T[d][p][key] / 1e3 for d in ds], color=c, marker=mk, ms=2.6, ls=ls, lw=1.2, label=lab)
    ax.set_yscale("log"); ax.set_ylim(3e-4, 3e3); ax.set_xticks(xs); ax.set_xlabel("$d$"); ax.set_ylabel("ms per syndrome")
    ax.set_title(f"({letter}) time, $p={float(p):.2f}$", fontsize=8); ax.grid(color=GRID, lw=0.5)
    ax.legend(fontsize=5.2, loc="upper left", ncol=2, handlelength=1.6, columnspacing=0.6)
    save(fig, f"{family}_time.pdf")


def topo_legend(family, data):
    h = [Line2D([], [], color=DIST[i], marker=MARK[i], ms=2.2, label=f"$d={d}$") for i, d in enumerate(data)]
    legend(h, f"legend_{family}.pdf", len(h), 3 * PANEL[0])


if __name__ == "__main__":
    for key, let, yl in [("G8", "a", True), ("G10", "b", False)]:
        if os.path.exists(os.path.join(RESULTS, f"small_{key}.json")): small_panel(key, let, yl)
    for key, let, yl in [("Q5", "a", True), ("Steane", "b", False), ("Shor", "c", False)]:
        if os.path.exists(os.path.join(RESULTS, f"small_{key}.json")): small_panel(key, let, yl)
    small_legend()
    for family in ("surface", "color"):
        data = topo_data(family)
        if not data: continue
        for key, let in zip(["exact", "l4", "l6", "uf", "bposd"], "abcde"):
            topo_panel(family, data, key, let)
        if os.path.exists(os.path.join(RESULTS, f"time_{family}.json")): time_panel(family, "f")
        topo_legend(family, data)
