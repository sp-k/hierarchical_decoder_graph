"""Figs. 1 and 2: logical error rate vs depolarizing strength for the two-input graph
codes and the five-qubit, Steane and Shor codes. Levels 0-3 of Algorithm 1 (2), the exact
decoder and the MIP decoder are tabulated over all syndromes, then applied to sampled errors.

Usage: python run_small.py [keys]      (default: G8,G10,Q5,Steane,Shor)
Output: results/small_<key>.json
"""
import sys

import numpy as np

from common import PS_SMALL, SHOTS_SMALL, save, small_codes
from fastdec import FastGraphDecoder
from qec import GraphFrameDecoder, MIPPauli, depolarizing, pauli_weight

LMAX = 3


def run(key, code, is_graph, rng):
    n, m = code.n, code.m
    dec = GraphFrameDecoder(code, code.A, code.B) if is_graph else GraphFrameDecoder(code)
    mip = MIPPauli(code)
    tab_h = np.zeros((LMAX + 1, 2 ** m, 2 * n), np.uint8)
    tab_m = np.zeros((2 ** m, 2 * n), np.uint8)
    for si in range(2 ** m):
        s = np.array([(si >> j) & 1 for j in range(m)], np.uint8)
        res, _ = dec.decode(s, LMAX)
        for l in range(LMAX + 1):
            tab_h[l, si] = res[l]
        tab_m[si] = mip.decode(s)
    # exact decoder (branch and bound, Section III.C) on every syndrome
    S_all = ((np.arange(2 ** m)[:, None] >> np.arange(m)) & 1).astype(np.uint8)
    f = FastGraphDecoder(code, code.A, code.B) if is_graph else FastGraphDecoder(code)
    out, w, cert = f.decode(S_all, lmax=1, method=1)
    tab_e = f.corrections(out)
    assert cert.all() and (code.syndrome(tab_e) == S_all).all()
    assert (w == pauli_weight(tab_m, n)).all(), "exact decoder must match MIP weights"
    weights = 1 << np.arange(m)
    rates = {"none": [], "mip": [], "exact": [], **{f"l{l}": [] for l in range(LMAX + 1)}}
    for p in PS_SMALL:
        E = depolarizing(n, p, SHOTS_SMALL, rng)
        s = code.syndrome(E)
        si = s.astype(np.int64) @ weights
        rates["none"].append(float((s.any(axis=1) | code.failed(E)).mean()))
        rates["mip"].append(float(code.failed(E ^ tab_m[si]).mean()))
        rates["exact"].append(float(code.failed(E ^ tab_e[si]).mean()))
        for l in range(LMAX + 1):
            rates[f"l{l}"].append(float(code.failed(E ^ tab_h[l][si]).mean()))
    print(key, code.name, " ".join(f"{k}@0.1={v[4]:.4f}" for k, v in rates.items()), flush=True)
    return dict(name=code.name, n=n, k=code.k, ps=PS_SMALL.tolist(), shots=SHOTS_SMALL,
                levels=LMAX, rates=rates)


if __name__ == "__main__":
    codes = small_codes()
    keys = sys.argv[1].split(",") if len(sys.argv) > 1 else list(codes)
    for key in keys:
        rng = np.random.default_rng(12345)
        save(f"small_{key}.json", run(key, *codes[key], rng))
