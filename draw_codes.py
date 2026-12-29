"""Draw the two-input graph codes of Appendix A: output graph G (circles, labels as in the
paper), input vertices h_1, h_2 (squares) and input-output edges (dashed, columns of B).
The order of the output vertices on the circle is chosen to avoid edges passing through
vertices and to reduce crossings.

Usage: python draw_codes.py    ->  figures/fig_code_8_2_3.{pdf,png}, fig_code_10_2_4.{pdf,png}
"""
import itertools
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import FIGURES, HERE

plt.rcParams.update({"font.family": "serif", "font.size": 8})
IN_COL = ["#d1495b", "#2a9d55"]
INPUT_POS = np.array([[-2.0, 0.0], [2.0, 0.0]])


def seg_point_dist(a, b, p):
    t = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0, 1)
    return np.linalg.norm(a + t * (b - a) - p)


def crosses(a, b, c, d):
    o = lambda p, q, r: np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
    return o(a, b, c) * o(a, b, d) < 0 and o(c, d, a) * o(c, d, b) < 0


def layout(A, B, rng, tries=4000):
    n, k = B.shape
    ang = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    slots = np.c_[np.cos(ang), np.sin(ang)]
    E = [(i, j) for i in range(n) for j in range(i + 1, n) if A[i, j]]
    best, best_score = None, np.inf
    for _ in range(tries):
        pos = slots[rng.permutation(n)]
        segs = [(pos[i], pos[j], {i, j}) for i, j in E]
        segs += [(INPUT_POS[c], pos[i], {i}) for c in range(k) for i in np.nonzero(B[:, c])[0]]
        hits = sum(seg_point_dist(a, b, pos[v]) < 0.16 for a, b, ends in segs for v in range(n) if v not in ends)
        cross = sum(crosses(a, b, c, d) for (a, b, e1), (c, d, e2) in itertools.combinations(segs, 2) if not e1 & e2)
        score = 1000 * hits + cross
        if score < best_score:
            best, best_score = pos, score
    return best


def draw(ax, A, B, J, title, rng):
    n, k = B.shape
    pos = layout(A, B, rng)
    for i in range(n):
        for j in range(i + 1, n):
            if A[i, j]:
                ax.plot(*pos[[i, j]].T, color="#9a9a9a", lw=0.9, zorder=1)
    for c in range(k):
        q = INPUT_POS[c]
        for i in np.nonzero(B[:, c])[0]:
            ax.plot([q[0], pos[i, 0]], [q[1], pos[i, 1]], color=IN_COL[c], lw=1.1, ls="--", zorder=2)
        ax.scatter(*q, s=280, marker="s", color="white", edgecolor=IN_COL[c], lw=1.4, zorder=3)
        ax.text(*q, f"$h_{c + 1}$", ha="center", va="center", zorder=4)
    for i in range(n):
        inJ = i in J
        ax.scatter(*pos[i], s=240, color="#0e3d7e" if inJ else "white", edgecolor="#0e3d7e", lw=1.2, zorder=3)
        ax.text(*pos[i], str(i + 1), ha="center", va="center", color="white" if inJ else "black", zorder=4)
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_xlim(-2.3, 2.3); ax.set_ylim(-1.3, 1.3)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    codes = [("code_8_2_3.npz", "$[\\![8,2,3]\\!]$", "fig_code_8_2_3"),
             ("code_10_2_4.npz", "$[\\![10,2,4]\\!]$", "fig_code_10_2_4")]
    for fn, title, out in codes:
        d = np.load(os.path.join(HERE, "codes", fn))
        A, B = d["A"], d["B"]
        J = [int(np.nonzero((B[:, c] == 1) & (B.sum(axis=1) == 1))[0][0]) for c in range(B.shape[1])]
        fig, ax = plt.subplots(figsize=(3.4, 2.2))
        draw(ax, A, B, J, title + ", $J=\\{%s\\}$" % ",".join(str(j + 1) for j in J), rng)
        fig.tight_layout(pad=0.2)
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(FIGURES, f"{out}.{ext}"), dpi=300)
        plt.close(fig)
        print(f"figures/{out}.pdf, .png")
