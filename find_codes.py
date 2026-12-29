"""Find the two-input graph codes of Appendix A and save them to codes/.

  [[8,2,3]]  random search over graphs and input columns, seed 2
  [[10,2,4]] simulated annealing over edges and input columns, seed 4

A pair (A, B) is accepted when every Pauli error of weight below d that commutes with all
stabilizers acts trivially on the code, i.e. the code has distance at least d.
Both searches are deterministic for a given seed and reproduce codes/code_8_2_3.npz and
codes/code_10_2_4.npz exactly.

Usage: python find_codes.py            (both codes)
       python find_codes.py 8 2 3 2    (n k d seed, random search for d = 3, annealing otherwise)
"""
import os
import sys

import numpy as np

from codes import graph_code
from qec import all_paulis_weight, pauli_weight, rank, symp

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "codes")
DEFAULT = [(8, 2, 3, 2), (10, 2, 4, 4)]


def undetected_logical(A, B, n, P):
    """Boolean mask over the Paulis P that commute with all stabilizers but act nontrivially."""
    c = graph_code(A, B, "")
    z = ~symp(P, c.H, n).any(axis=1)
    f = np.zeros(len(P), bool)
    f[z] = c.failed(P[z])
    return f


def random_search(n, k, d, seed, max_tries=10 ** 7):
    rng = np.random.default_rng(seed)
    P = [all_paulis_weight(n, w) for w in range(1, d)]
    for _ in range(max_tries):
        pe = rng.uniform(0.3, 0.8)
        A = np.triu((rng.random((n, n)) < pe).astype(np.uint8), 1); A = A + A.T
        B = rng.integers(0, 2, (n, k)).astype(np.uint8)
        if rank(B) < k:
            continue
        try:
            if not any(undetected_logical(A, B, n, Pw).any() for Pw in P):
                return A, B
        except AssertionError:          # graph_code rejects (A, B) that do not give k inputs
            continue
    raise RuntimeError("no code found")


def annealing(n, k, d, seed, restarts=10 ** 4, steps=4000):
    rng = np.random.default_rng(seed)
    P = np.concatenate([all_paulis_weight(n, w) for w in range(1, d)])
    Pw = pauli_weight(P, n)

    def cost(A, B):                     # undetected errors, lighter ones weighted more
        if rank(B) < k:
            return 10 ** 9
        return int((undetected_logical(A, B, n, P) * (10.0 ** (d - Pw))).sum())

    for _ in range(restarts):
        A = np.triu((rng.random((n, n)) < 0.6).astype(np.uint8), 1); A = A + A.T
        B = rng.integers(0, 2, (n, k)).astype(np.uint8)
        cur, T = cost(A, B), 2.0
        for _ in range(steps):
            A2, B2 = A.copy(), B.copy()
            if rng.random() < 0.85:                       # flip an edge
                i, j = rng.choice(n, 2, replace=False); A2[i, j] ^= 1; A2[j, i] ^= 1
            else:                                         # flip an input-output edge
                B2[rng.integers(n), rng.integers(k)] ^= 1
            c2 = cost(A2, B2)
            if c2 <= cur or rng.random() < np.exp(-(c2 - cur) / T):
                A, B, cur = A2, B2, c2
            T *= 0.999
            if cur == 0:
                return A, B
    raise RuntimeError("no code found")


def find(n, k, d, seed):
    A, B = (random_search if d == 3 else annealing)(n, k, d, seed)
    os.makedirs(OUT, exist_ok=True)
    fn = os.path.join(OUT, f"code_{n}_{k}_{d}.npz")
    np.savez(fn, A=A, B=B)
    print(f"[[{n},{k},{d}]] seed {seed}: {int(A.sum() // 2)} edges -> {fn}", flush=True)


if __name__ == "__main__":
    for args in ([tuple(map(int, sys.argv[1:5]))] if len(sys.argv) > 1 else DEFAULT):
        find(*args)
