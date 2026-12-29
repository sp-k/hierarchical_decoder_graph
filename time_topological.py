"""Tables IV and V and panel (f) of Figs. 3 and 4: average decoding time per syndrome at
p = 0.06 and 0.10 for all decoders of run_topological.py, measured on one core. Every
decoder is called from Python once per syndrome, so all timings include the same call overhead.

Usage: python time_topological.py surface|color [d1,d2,...]   (default d = 3,5,7,9)
Output: results/time_<family>.json   (microseconds per syndrome)
"""
import sys
import time

import numpy as np
from ldpc import BpOsdDecoder
from ldpc.union_find_decoder import UnionFindDecoder

from common import DISTANCES, TIME_PS, bitflip_samples, save, topo_code
from fastdec import FastCSSDecoder, HighsMIP

SHOTS = 1000
UF_METHOD = {"surface": "peeling", "color": "inversion"}


def per_syndrome_us(f, S):
    t = time.perf_counter(); f(S); return (time.perf_counter() - t) / len(S) * 1e6


def run(family, d):
    HX, HZ, seed = topo_code(family, d)
    n = HX.shape[1]
    dec, mip = FastCSSDecoder(HX, HZ), HighsMIP(HZ)
    uf = UnionFindDecoder(HZ, uf_method=UF_METHOD[family])
    rng = np.random.default_rng(1000 + seed)
    out = {}
    for p in TIME_PS:
        _, S = bitflip_samples(HZ, n, p, SHOTS, rng)
        bp = BpOsdDecoder(HZ, error_rate=float(p), bp_method="product_sum", max_iter=n,
                          osd_method="OSD_CS", osd_order=7)
        dec.decode(S[:10], lmax=2, method=1)                    # warm-up
        r = {f"l{l}": per_syndrome_us(lambda X, l=l: [dec.decode_one(s, lmax=l, method=0) for s in X], S)
             for l in (4, 6)}
        r["exact"] = per_syndrome_us(lambda X: [dec.decode_one(s, lmax=2, method=1, budget=10 ** 10)
                                                for s in X], S)
        r["mip"] = per_syndrome_us(lambda X: [mip.decode(s) for s in X], S)
        r["uf"] = per_syndrome_us(lambda X: [uf.decode(s) for s in X], S)
        r["bposd"] = per_syndrome_us(lambda X: [bp.decode(s) for s in X], S)
        out[str(p)] = r
        print(family, d, p, {k: round(v, 2) for k, v in r.items()}, flush=True)
    return out


if __name__ == "__main__":
    family = sys.argv[1]
    ds = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else DISTANCES
    save(f"time_{family}.json", {str(d): run(family, d) for d in ds})
