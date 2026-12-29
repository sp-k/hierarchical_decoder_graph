"""Table II: decoding time per syndrome at p = 0.1 (depolarizing) for the small codes:
Algorithm 1 up to level 3, the exact decoder and the MIP decoder (HiGHS). Every decoder is
called from Python once per syndrome, so all timings include the same call overhead.

Usage: python time_small.py
Output: results/time_small.json
"""
import time

import numpy as np

from common import save, small_codes
from fastdec import FastGraphDecoder, HighsMIP
from qec import depolarizing, pauli_weight

out = {}
rng = np.random.default_rng(77)
for key, (code, is_graph) in small_codes().items():
    f = FastGraphDecoder(code, code.A, code.B) if is_graph else FastGraphDecoder(code)
    mip = HighsMIP(code.H, pauli_n=code.n)
    E = depolarizing(code.n, 0.1, 5000, rng)
    S = code.syndrome(E)
    f.decode(S[:100], 3, 0)                                     # warm-up
    one = lambda **kw: [f.decode_one(s, **kw) for s in S]
    t = time.perf_counter(); one(lmax=3, method=0); th = (time.perf_counter() - t) / len(S) * 1e6
    t = time.perf_counter(); one(lmax=1, method=1); te = (time.perf_counter() - t) / len(S) * 1e6
    Sm = S[:1000]
    t = time.perf_counter(); W = [pauli_weight(mip.decode(s), code.n)[0] for s in Sm]
    tm = (time.perf_counter() - t) / len(Sm) * 1e6
    o, w, c = f.decode(Sm, lmax=1, method=1)
    assert c.all() and (np.array(W) == w).all(), "exact decoder must match MIP weights"
    out[key] = dict(name=code.name, t_hier_us=th, t_exact_us=te, t_mip_us=tm)
    print(key, code.name, "hier %.2f us  exact %.2f us  mip %.0f us" % (th, te, tm), flush=True)
save("time_small.json", out)
