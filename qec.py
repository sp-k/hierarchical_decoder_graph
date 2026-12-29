"""Stabilizer-code utilities, hierarchical decoders (Secs. IV, VI, VII) and MIP decoders.

Paulis are binary vectors (z|x) of length 2n, phases ignored.
"""
import ctypes
import itertools
import os
import time

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csr_matrix, hstack, identity, vstack

_lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libhier.so"))
_u64p = ctypes.POINTER(ctypes.c_uint64)
_lib.hier.restype = ctypes.c_int
_lib.hier.argtypes = [ctypes.c_int, _u64p, _u64p, ctypes.c_int, _u64p, _u64p,
                      ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
                      _u64p, _u64p, ctypes.POINTER(ctypes.c_int)]


# ----------------------------------------------------------------- GF(2)
def rref(M):
    M = np.array(M, dtype=np.uint8) % 2
    piv, r = [], 0
    for c in range(M.shape[1]):
        rows = np.nonzero(M[r:, c])[0]
        if len(rows) == 0:
            continue
        p = r + rows[0]
        M[[r, p]] = M[[p, r]]
        others = np.nonzero(M[:, c])[0]
        others = others[others != r]
        M[others] ^= M[r]
        piv.append(c)
        r += 1
        if r == M.shape[0]:
            break
    return M[:r], piv


def rank(M):
    return len(rref(M)[1])


def nullspace(M):
    """Basis (rows) of {v : M v = 0}."""
    M = np.array(M, dtype=np.uint8) % 2
    n = M.shape[1]
    R, piv = rref(M)
    free = [c for c in range(n) if c not in piv]
    basis = []
    for f in free:
        v = np.zeros(n, np.uint8)
        v[f] = 1
        for row, p in zip(R, piv):
            if row[f]:
                v[p] = 1
        basis.append(v)
    return np.array(basis, np.uint8).reshape(-1, n)


def inv(M):
    k = M.shape[0]
    R, piv = rref(np.concatenate([M % 2, np.eye(k, dtype=np.uint8)], 1))
    assert piv[:k] == list(range(k)), "singular"
    return R[:, k:]


def solve(M, b):
    """One solution x of M x = b (M full row rank)."""
    m, n = M.shape
    R, piv = rref(np.concatenate([M % 2, b.reshape(-1, 1) % 2], 1))
    x = np.zeros(n, np.uint8)
    for row, p in zip(R, piv):
        x[p] = row[-1]
    return x


def symp(P, Q, n):
    """Symplectic products of rows of P with rows of Q."""
    P = np.atleast_2d(P).astype(np.int64)
    Q = np.atleast_2d(Q).astype(np.int64)
    return (P[:, n:] @ Q[:, :n].T + P[:, :n] @ Q[:, n:].T) % 2


def pauli_weight(P, n):
    P = np.atleast_2d(P)
    return np.count_nonzero(P[:, :n] | P[:, n:], axis=1)


# ------------------------------------------------------------- packing
def pack_pauli(v, n):
    z = int("".join(map(str, v[:n][::-1].tolist())) or "0", 2)
    x = int("".join(map(str, v[n:][::-1].tolist())) or "0", 2)
    return z, x


def unpack_pauli(lo, hi, n):
    v = np.zeros(2 * n, np.uint8)
    for i in range(n):
        v[i] = (lo >> i) & 1
        v[n + i] = (hi >> i) & 1
    return v


def pack_bin(v):
    n = len(v)
    val = int("".join(map(str, v[::-1].tolist())) or "0", 2)
    return val & ((1 << 64) - 1), val >> 64


def unpack_bin(lo, hi, n):
    val = lo | (hi << 64)
    return np.array([(val >> i) & 1 for i in range(n)], np.uint8)


def _arr(vals):
    a = (ctypes.c_uint64 * max(1, len(vals)))(*vals)
    return a


class HierCore:
    """Wraps the C enumeration for fixed generator / logical lists."""

    def __init__(self, gens, logicals, mode):
        self.mode = mode
        self.N = len(gens)
        self.glo = _arr([g[0] for g in gens])
        self.ghi = _arr([g[1] for g in gens])
        self.L = len(logicals)
        self.llo = _arr([l[0] for l in logicals])
        self.lhi = _arr([l[1] for l in logicals])

    def run(self, base, lmax):
        olo = (ctypes.c_uint64 * (lmax + 1))()
        ohi = (ctypes.c_uint64 * (lmax + 1))()
        ow = (ctypes.c_int * (lmax + 1))()
        stop = _lib.hier(self.N, self.glo, self.ghi, self.L, self.llo, self.lhi,
                         ctypes.c_uint64(base[0]), ctypes.c_uint64(base[1]), lmax, self.mode,
                         olo, ohi, ow)
        return [(olo[l], ohi[l]) for l in range(lmax + 1)], list(ow), stop


# ------------------------------------------------------------ codes
class StabilizerCode:
    """General [[n,k]] code from check matrix H (m x 2n), rows (z|x)."""

    def __init__(self, H, name=""):
        self.H = np.array(H, np.uint8) % 2
        self.m, n2 = self.H.shape
        self.n = n2 // 2
        self.k = self.n - self.m
        self.name = name
        assert rank(self.H) == self.m
        assert not symp(self.H, self.H, self.n).any()
        # normalizer basis: v with <h_i, v> = 0  <=>  [Hx | Hz] v = 0
        n = self.n
        self.Nbasis = nullspace(np.concatenate([self.H[:, n:], self.H[:, :n]], 1))

    def syndrome(self, E):
        return symp(E, self.H, self.n).astype(np.uint8)

    def failed(self, R):
        """R has zero syndrome; failure iff R not in the stabilizer group."""
        return symp(R, self.Nbasis, self.n).any(axis=1)

    def distance(self, dmax=6):
        n = self.n
        for w in range(1, dmax + 1):
            P = all_paulis_weight(n, w)
            ok = ~symp(P, self.H, n).any(axis=1)
            if ok.any() and self.failed(P[ok]).any():
                return w
        return None


def all_paulis_weight(n, w):
    rows = []
    for supp in itertools.combinations(range(n), w):
        for types in itertools.product((1, 2, 3), repeat=w):
            v = np.zeros(2 * n, np.uint8)
            for q, t in zip(supp, types):
                if t & 1:
                    v[q] = 1          # Z component
                if t & 2:
                    v[n + q] = 1      # X component
            rows.append(v)
    return np.array(rows, np.uint8)


def graph_code_H(A, B):
    """Stabilizer generators K_v of the graph code (A,B) (Sec. II-C),
    plus frame data J, beta."""
    A = np.array(A, np.uint8)
    B = np.array(B, np.uint8).reshape(A.shape[0], -1)
    n, k = B.shape
    for J in itertools.combinations(range(n), k):
        if rank(B[list(J)]) == k:
            break
    J = list(J)
    beta = (B.astype(np.int64) @ inv(B[J]).astype(np.int64)) % 2
    Jc = [v for v in range(n) if v not in J]
    rows = []
    for v in Jc:
        x = np.zeros(n, np.int64)
        x[v] = 1
        x[J] = beta[v]
        rows.append(np.concatenate([(A @ x) % 2, x]))
    return np.array(rows, np.uint8), J, Jc, beta.astype(np.uint8)


# --------------------------------------------- LC reduction to graph form
def lc_to_graph(code, rng=np.random.default_rng(0)):
    """Find local Clifford W (as per-qubit 2x2 maps on (z_i,x_i)), adjacency A
    and input map B such that W S W^dag = S^G of the graph code (A,B)."""
    n, H = code.n, code.H
    # extend stabilizer to a maximal isotropic group (add logical Z's)
    T = H.copy()
    span_rank = rank(T)
    N = code.Nbasis
    while T.shape[0] < n:
        c = rng.integers(0, 2, N.shape[0]).astype(np.uint8)
        v = (c @ N) % 2
        if symp(v, T, n).any():
            continue
        if rank(np.vstack([T, v])) > span_rank:
            T = np.vstack([T, v])
            span_rank += 1
    # Hadamards making the X-block invertible
    for size in range(n + 1):
        found = None
        for Hs in itertools.combinations(range(n), size):
            T2 = T.copy()
            for q in Hs:
                T2[:, [q, n + q]] = T2[:, [n + q, q]]
            if rank(T2[:, n:]) == n:
                found = Hs
                break
        if found is not None:
            break
    Hs = set(found)
    T2 = T.copy()
    for q in Hs:
        T2[:, [q, n + q]] = T2[:, [n + q, q]]
    T3 = (inv(T2[:, n:]).astype(np.int64) @ T2.astype(np.int64)) % 2
    Z = T3[:, :n]
    assert (Z == Z.T).all()
    Ps = {q for q in range(n) if Z[q, q]}
    # per-qubit maps: apply H (if q in Hs) then P (if q in Ps): (z,x)->(z^x,x)
    maps = []
    for q in range(n):
        M = np.eye(2, dtype=np.uint8)          # acts on column vector (z,x)
        if q in Hs:
            M = (np.array([[0, 1], [1, 0]], np.uint8) @ M) % 2
        if q in Ps:
            M = (np.array([[1, 1], [0, 1]], np.uint8) @ M) % 2
        maps.append(M)
    A = Z.copy()
    np.fill_diagonal(A, 0)
    Hg = apply_lc(H, maps, n)
    # every row must be of the form (Ax; x)
    X = Hg[:, n:]
    assert ((X.astype(np.int64) @ A) % 2 == Hg[:, :n]).all()
    B = nullspace(X).T                        # columns span K^perp, n x k
    return maps, A.astype(np.uint8), B.astype(np.uint8)


def apply_lc(P, maps, n):
    P = np.atleast_2d(P).copy()
    out = P.copy()
    for q, M in enumerate(maps):
        z, x = P[:, q], P[:, n + q]
        out[:, q] = (M[0, 0] * z + M[0, 1] * x) % 2
        out[:, n + q] = (M[1, 0] * z + M[1, 1] * x) % 2
    return out


def invert_maps(maps):
    out = []
    for M in maps:
        a, b, c, d = M.ravel()
        out.append(np.array([[d, b], [c, a]], np.uint8))   # inverse of 2x2 GF(2), det=1
    return out


# ------------------------------------------------------------- decoders
class GraphFrameDecoder:
    """Hierarchical decoder of Sec. IV, run in the graph frame of Sec. VI."""

    def __init__(self, code, A=None, B=None):
        self.code = code
        n = code.n
        if A is None:
            self.maps, A, B = lc_to_graph(code)
        else:
            self.maps = [np.eye(2, dtype=np.uint8)] * n
        self.inv_maps = invert_maps(self.maps)
        Kg, J, Jc, beta = graph_code_H(A, B)
        self.A, self.J, self.Jc, self.beta = A, J, Jc, beta
        # M: transformed original generators in terms of K_v (v in Jc)
        Hg = apply_lc(code.H, self.maps, n)
        M = Hg[:, n:][:, Jc]                      # M_iv = x_i(v)
        self.Minv = inv(M)
        gens = []
        for i in range(n):
            S = np.concatenate([A[:, i], np.eye(n, dtype=np.uint8)[i]])
            gens.append(pack_pauli(S, n))
        logs = []
        k = beta.shape[1]
        for a in itertools.product([0, 1], repeat=k):
            z = (beta.astype(np.int64) @ np.array(a, np.int64)) % 2 if k else np.zeros(n, int)
            logs.append(pack_pauli(np.concatenate([z, np.zeros(n, int)]).astype(np.uint8), n))
        self.core = HierCore(gens, logs, mode=0)
        self.n = n

    def decode(self, s, lmax):
        n = self.n
        sigma = (self.Minv.astype(np.int64) @ s.astype(np.int64)) % 2
        base = np.zeros(2 * n, np.uint8)
        for i, v in enumerate(self.Jc):
            base[v] = sigma[i]
        outs, ws, stop = self.core.run(pack_pauli(base, n), lmax)
        res = [apply_lc(unpack_pauli(lo, hi, n), self.inv_maps, n)[0] for lo, hi in outs]
        return res, stop


class CSSBitFlipDecoder:
    """Sec. VII decoder for X errors (Z-checks H_Z, X-stabilizers H_X)."""

    def __init__(self, HX, HZ):
        self.HX, self.HZ = np.array(HX, np.uint8), np.array(HZ, np.uint8)
        n = self.HX.shape[1]
        self.n = n
        R, piv = rref(self.HX)
        self.R, self.piv = R, piv
        # X logicals: ker H_Z modulo row(H_X), reduced on pivots
        ker = nullspace(self.HZ)
        logs, cur = [], R.copy()
        for v in ker:
            if rank(np.vstack([cur, v])) > cur.shape[0]:
                logs.append(self._red(v))
                cur = np.vstack([cur, v])
        self.k = len(logs)
        self.kerHX = nullspace(self.HX)      # failure test vectors
        gens = [pack_bin(r) for r in R]
        combos = []
        for a in itertools.product([0, 1], repeat=self.k):
            v = np.zeros(n, np.uint8)
            for aj, l in zip(a, logs):
                if aj:
                    v ^= l
            combos.append(pack_bin(v))
        self.core = HierCore(gens, combos, mode=1)
        # right inverse of H_Z for a particular solution
        RZ, pz = rref(np.concatenate([self.HZ, np.eye(self.HZ.shape[0], dtype=np.uint8)], 1))
        self.rZ = rank(self.HZ)

    def _red(self, v):
        v = v.copy()
        for row, p in zip(self.R, self.piv):
            if v[p]:
                v ^= row
        return v

    def decode(self, s, lmax):
        r = self._red(solve(self.HZ, s))
        outs, ws, stop = self.core.run(pack_bin(r), lmax)
        return [unpack_bin(lo, hi, self.n) for lo, hi in outs], stop

    def failed(self, R):
        return ((np.atleast_2d(R).astype(np.int64) @ self.kerHX.T.astype(np.int64)) % 2).any(axis=1)


class MIPPauli:
    """min weight Pauli with given syndrome (Sec. II, MIP formulation)."""

    def __init__(self, code):
        n, m, H = code.n, code.m, code.H
        Hz, Hx = csr_matrix(H[:, :n].astype(float)), csr_matrix(H[:, n:].astype(float))
        Z = csr_matrix((m, n))
        # variables [z, x, w, q]
        eq = hstack([Hx, Hz, Z, -2 * identity(m)])
        I = identity(n)
        ineq = vstack([hstack([-I, csr_matrix((n, n)), I, csr_matrix((n, m))]),
                       hstack([csr_matrix((n, n)), -I, I, csr_matrix((n, m))])])
        self.eq, self.ineq = eq.tocsr(), ineq.tocsr()
        self.c = np.concatenate([np.zeros(2 * n), np.ones(n), np.zeros(m)])
        self.bounds = Bounds(np.zeros(3 * n + m), np.concatenate([np.ones(3 * n), n * np.ones(m)]))
        self.integrality = np.ones(3 * n + m)
        self.n, self.m = n, m

    def decode(self, s):
        cons = [LinearConstraint(self.eq, s.astype(float), s.astype(float)),
                LinearConstraint(self.ineq, 0, np.inf)]
        r = milp(self.c, constraints=cons, bounds=self.bounds, integrality=self.integrality)
        v = np.round(r.x).astype(np.uint8)
        return np.concatenate([v[:self.n], v[self.n:2 * self.n]])


class MIPBinary:
    """min |e| subject to H e = s (mod 2)."""

    def __init__(self, H):
        H = np.array(H, np.uint8)
        m, n = H.shape
        self.eq = hstack([csr_matrix(H.astype(float)), -2 * identity(m)]).tocsr()
        self.c = np.concatenate([np.ones(n), np.zeros(m)])
        self.bounds = Bounds(np.zeros(n + m), np.concatenate([np.ones(n), n * np.ones(m)]))
        self.integrality = np.ones(n + m)
        self.n = n

    def decode(self, s):
        r = milp(self.c, constraints=[LinearConstraint(self.eq, s.astype(float), s.astype(float))],
                 bounds=self.bounds, integrality=self.integrality)
        return np.round(r.x[:self.n]).astype(np.uint8)


# ------------------------------------------------------------ noise
def depolarizing(n, p, shots, rng):
    r = rng.random((shots, n))
    t = rng.integers(1, 4, (shots, n))
    hit = r < p
    z = (hit & ((t & 1) > 0)).astype(np.uint8)
    x = (hit & ((t & 2) > 0)).astype(np.uint8)
    return np.concatenate([z, x], 1)
