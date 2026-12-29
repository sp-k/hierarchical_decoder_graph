"""Assemble Figs. 1-4 of the paper from the panels in subfigures/ (run make_subfigures.py first).

Usage: python make_figures.py
Output: figures/fig_graph_codes.pdf, fig_stab_codes.pdf, fig_surface.pdf, fig_color.pdf
"""
import os

from pypdf import PageObject, PdfReader, PdfWriter, Transformation

from common import FIGURES, SUBFIGS

LAYOUTS = {   # figure: (legend, rows of panels)
    "fig_graph_codes.pdf": ("legend_small2.pdf", [["small_G8.pdf", "small_G10.pdf"]]),
    "fig_stab_codes.pdf": ("legend_small3.pdf", [["small_Q5.pdf", "small_Steane.pdf", "small_Shor.pdf"]]),
    "fig_surface.pdf": ("legend_surface.pdf", [["surface_exact.pdf", "surface_l4.pdf", "surface_l6.pdf"],
                                               ["surface_uf.pdf", "surface_bposd.pdf", "surface_time.pdf"]]),
    "fig_color.pdf": ("legend_color.pdf", [["color_exact.pdf", "color_l4.pdf", "color_l6.pdf"],
                                           ["color_uf.pdf", "color_bposd.pdf", "color_time.pdf"]]),
}


def page(name):
    return PdfReader(os.path.join(SUBFIGS, name)).pages[0]


def assemble(out, legend, rows):
    panels = [[page(f) for f in row] for row in rows]
    pw, ph = (float(x) for x in panels[0][0].mediabox[2:])
    leg = page(legend)
    lw, lh = (float(x) for x in leg.mediabox[2:])
    width = max(len(r) for r in panels) * pw
    height = len(panels) * ph + lh
    canvas = PageObject.create_blank_page(width=width, height=height)
    for i, row in enumerate(panels):
        y = height - lh - (i + 1) * ph
        for j, p in enumerate(row):
            canvas.merge_transformed_page(p, Transformation().translate(j * pw, y))
    canvas.merge_transformed_page(leg, Transformation().translate((width - lw) / 2, height - lh))
    w = PdfWriter(); w.add_page(canvas)
    with open(os.path.join(FIGURES, out), "wb") as f:
        w.write(f)
    print("figures/" + out)


if __name__ == "__main__":
    for out, (legend, rows) in LAYOUTS.items():
        if all(os.path.exists(os.path.join(SUBFIGS, f)) for r in rows for f in r):
            assemble(out, legend, rows)
        else:
            print("skipped", out, "(missing panels)")
