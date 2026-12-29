"""Shared settings: codes, noise samples and output paths."""
import json
import os

import numpy as np

from codes import five_qubit, graph_code, rotated_surface, shor, steane
from colorcode import color666

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
SUBFIGS = os.path.join(HERE, "subfigures")
FIGURES = os.path.join(HERE, "figures")
for _d in (RESULTS, SUBFIGS, FIGURES):
    os.makedirs(_d, exist_ok=True)

DISTANCES = (3, 5, 7, 9)                                # surface and color codes
PS_TOPO = np.round(np.arange(0.04, 0.161, 0.01), 3)     # bit-flip strengths
PS_SMALL = np.round(np.arange(0.02, 0.301, 0.02), 3)    # depolarizing strengths
SHOTS_TOPO = 4000
SHOTS_SMALL = 20000
TIME_PS = (0.06, 0.10)                                  # timing tables


def save(name, obj):
    with open(os.path.join(RESULTS, name), "w") as f:
        json.dump(obj, f, indent=1)


def load(name):
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)


def small_codes():
    """Codes of Figs. 1 and 2: key -> (StabilizerCode, given as graph code?)."""
    def npz(fn, name):
        d = np.load(os.path.join(HERE, "codes", fn))
        return graph_code(d["A"], d["B"], name)
    return {
        "G8": (npz("code_8_2_3.npz", "[[8,2,3]]"), True),
        "G10": (npz("code_10_2_4.npz", "[[10,2,4]]"), True),
        "Q5": (five_qubit(), False),
        "Steane": (steane(), False),
        "Shor": (shor(), False),
    }


def topo_code(family, d):
    """(HX, HZ, seed) for the X-part decoding of a rotated surface or 6.6.6 color code."""
    if family == "surface":
        HX, HZ = rotated_surface(d)
        return HX, HZ, 200 + d
    if family == "color":
        H, _ = color666(d, 1)
        return H, H, 300 + d
    raise ValueError(family)


def bitflip_samples(HZ, n, p, shots, rng):
    E = (rng.random((shots, n)) < p).astype(np.uint8)
    S = ((E.astype(np.int64) @ HZ.T) % 2).astype(np.uint8)
    return E, S
