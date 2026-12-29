"""Figs. 3 and 4: logical error rates of rotated surface codes and 6.6.6 color codes
under bit-flip noise. All decoders act on the same samples (X-part of Algorithm 3):
levels l_max = 2, 4, 6, the exact decoder (branch and bound), the MIP decoder (HiGHS),
union-find (ldpc; peeling for surface codes, inversion for color codes) and BP+OSD
(ldpc; product-sum BP with at most n iterations, OSD-CS of order 7).

Usage: python run_topological.py surface|color [d1,d2,...]   (default d = 3,5,7,9)
Output: results/<family>_d<d>.json
"""
import sys
import time

import numpy as np
from ldpc import BpOsdDecoder
from ldpc.union_find_decoder import UnionFindDecoder

from common import DISTANCES, PS_TOPO, SHOTS_TOPO, bitflip_samples, save, topo_code
from fastdec import FastCSSDecoder, HighsMIP

LEVELS = (2, 4, 6)
MIP_SHOTS = {"surface": SHOTS_TOPO, "color": SHOTS_TOPO}
UF_METHOD = {"surface": "peeling", "color": "inversion"}


def valid(U, S, HZ):
    return float((((U.astype(np.int64) @ HZ.T) % 2) == S).all(axis=1).mean())


def run(family, d):
    HX, HZ, seed = topo_code(family, d)
    n = HX.shape[1]
    dec, mip = FastCSSDecoder(HX, HZ), HighsMIP(HZ)
    uf = UnionFindDecoder(HZ, uf_method=UF_METHOD[family])
    rng = np.random.default_rng(seed)
    r = dict(family=family, d=d, n=n, ps=PS_TOPO.tolist(), shots=SHOTS_TOPO,
             shots_mip=MIP_SHOTS[family], exact=[], cert=[], mip=[], uf=[], bposd=[],
             uf_valid=[], bposd_valid=[], **{f"l{l}": [] for l in LEVELS})
    for p in PS_TOPO:
        t0 = time.perf_counter()
        E, S = bitflip_samples(HZ, n, p, SHOTS_TOPO, rng)
        for l in LEVELS:
            o, _, _ = dec.decode(S, lmax=l, method=0)
            r[f"l{l}"].append(float(dec.failed(E ^ dec.corrections(o)).mean()))
        o, _, c = dec.decode(S, lmax=2, method=1, budget=10 ** 10)
        r["exact"].append(float(dec.failed(E ^ dec.corrections(o)).mean()))
        r["cert"].append(float(c.mean()))
        Nm = MIP_SHOTS[family]
        Um = np.array([mip.decode(s) for s in S[:Nm]], dtype=np.uint8)
        r["mip"].append(float(dec.failed(E[:Nm] ^ Um).mean()))
        Uu = np.array([uf.decode(s) for s in S], dtype=np.uint8)
        r["uf"].append(float(dec.failed(E ^ Uu).mean())); r["uf_valid"].append(valid(Uu, S, HZ))
        bp = BpOsdDecoder(HZ, error_rate=float(p), bp_method="product_sum", max_iter=n,
                          osd_method="OSD_CS", osd_order=7)
        Ub = np.array([bp.decode(s) for s in S], dtype=np.uint8)
        r["bposd"].append(float(dec.failed(E ^ Ub).mean())); r["bposd_valid"].append(valid(Ub, S, HZ))
        print(f"{family} d={d} p={p:.2f} exact {r['exact'][-1]:.4f} (cert {r['cert'][-1]:.2f}) "
              f"mip {r['mip'][-1]:.4f} l2 {r['l2'][-1]:.4f} l4 {r['l4'][-1]:.4f} l6 {r['l6'][-1]:.4f} "
              f"uf {r['uf'][-1]:.4f} bposd {r['bposd'][-1]:.4f}  [{time.perf_counter() - t0:.0f} s]", flush=True)
    return r


if __name__ == "__main__":
    family = sys.argv[1]
    ds = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else DISTANCES
    for d in ds:
        save(f"{family}_d{d}.json", run(family, d))
