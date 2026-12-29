"""Batched decoders: hierarchical + branch-and-bound (dec2.c) and a reusable HiGHS MIP."""
import ctypes
import itertools
import os

import highspy
import numpy as np

from qec import GraphFrameDecoder, inv, nullspace, rank, rref, solve

_lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libdec2.so"))
_P = ctypes.POINTER(ctypes.c_uint64)
_I = ctypes.POINTER(ctypes.c_int)
_lib.decode_batch.argtypes = [ctypes.c_int, ctypes.c_int, _P, ctypes.c_int, _P, ctypes.c_int, _P,
                              ctypes.c_int, _P, _P, _P, _P, ctypes.c_int, ctypes.c_int, _P, _P,
                              ctypes.c_int, _P, ctypes.c_int,
                              ctypes.c_int, ctypes.c_longlong, _P, _I, _I]
_lib.decode_batch.restype = None
_lib.decoder_init.argtypes = [ctypes.c_int, ctypes.c_int, _P, ctypes.c_int, _P, ctypes.c_int, _P,
                              ctypes.c_int, _P, _P, _P, _P, ctypes.c_int, ctypes.c_int, _P, _P]
_lib.decoder_init.restype = ctypes.c_void_p
_lib.decode_single.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
                               ctypes.c_longlong, _P, _I, _I]
_lib.decode_single.restype = None


def _words(bits):
    """bit vector (len <= 128) -> (lo, hi) uint64."""
    v = 0
    for i in np.nonzero(bits)[0]:
        v |= 1 << int(i)
    return v & ((1 << 64) - 1), v >> 64


def _pauli_words(vec, n):
    """(z|x) vector -> (lo=z mask, hi=x mask)."""
    return _words(vec[:n])[0], _words(vec[n:])[0]


def _arr(pairs):
    flat = [w for p in pairs for w in p] or [0, 0]
    return np.ascontiguousarray(np.array(flat, dtype=np.uint64))


def _ptr(a):
    return a.ctypes.data_as(_P)


class _Batched:
    def _setup(self, mode, cols, logs, G, Gb, piv, lcmask, nbits):
        self.mode = mode
        self.cols = _arr(cols + [(0, 0)] * (128 - len(cols)))
        self.logs, self.L = _arr(logs), len(logs)
        self.G, self.N = _arr(G), len(G)
        self.Gb, self.Nb = _arr(Gb), len(Gb)
        self.piv = _arr(piv)
        # frozen[t]: bits not touched by Gb[t:]
        full = (1 << nbits) - 1
        fro, acc = [], 0
        sup = []
        for lo, hi in Gb:
            sup.append(lo | hi if mode == 0 else lo | (hi << 64))
        for t in range(len(Gb), -1, -1):
            f = full & ~acc
            fro.append((f & ((1 << 64) - 1), f >> 64) if mode == 1 else (f, 0))
            if t > 0:
                acc |= sup[t - 1]
        self.frozen = _arr(fro[::-1])
        self.lcmask = None if lcmask is None else np.array(lcmask, dtype=np.uint64)
        self.nchk, self.cmax, self.chk, self.active = 0, 1, _arr([]), _arr([])
        self._fro_ints = fro[::-1]

    def set_checks(self, Hdet):
        """Enable the syndrome-count bound (binary mode)."""
        Hdet = np.array(Hdet, np.uint8)
        masks = [_words(r) for r in Hdet]
        self.nchk, self.cmax = len(masks), int(Hdet.sum(0).max())
        self.chk = _arr(masks)
        act = []
        for flo, fhi in self._fro_ints:
            a = 0
            for ci, (lo, hi) in enumerate(masks):
                if (lo & ~flo) | (hi & ~fhi):
                    a |= 1 << ci
            act.append((a & ((1 << 64) - 1), a >> 64))
        self.active = _arr(act)

    def decode_one(self, s, lmax, method=1, budget=10 ** 9):
        """Decode a single syndrome. The code data is passed to C once (decoder_init), so each
        call only transfers the syndrome; used to time all decoders one syndrome at a time."""
        if not hasattr(self, "_h"):
            self._h = ctypes.c_void_p(_lib.decoder_init(
                self.mode, len(s), _ptr(self.cols), self.L, _ptr(self.logs), self.N, _ptr(self.G),
                self.Nb, _ptr(self.Gb), _ptr(self.frozen), _ptr(self.piv),
                _ptr(self.lcmask) if self.lcmask is not None else None,
                self.nchk, self.cmax, _ptr(self.chk), _ptr(self.active)))
            self._o, self._w, self._c = np.zeros(2, np.uint64), ctypes.c_int(), ctypes.c_int()
            self._op, self._pw = _ptr(self._o), (1 << np.arange(64, dtype=np.uint64))
        s = np.asarray(s, np.uint64)
        lo = int(s[:64] @ self._pw[:len(s[:64])]); hi = int(s[64:] @ self._pw[:len(s[64:])]) if len(s) > 64 else 0
        _lib.decode_single(self._h, lo, hi, lmax, method, budget, self._op,
                           ctypes.byref(self._w), ctypes.byref(self._c))
        return self._o.reshape(1, 2).copy(), self._w.value, bool(self._c.value)

    def decode(self, S, lmax, method=1, budget=10 ** 9):
        S = np.atleast_2d(S)
        ns = S.shape[0]
        syn = _arr([_words(s) for s in S])
        out = np.zeros(2 * ns, np.uint64)
        ow = np.zeros(ns, np.int32)
        cert = np.zeros(ns, np.int32)
        _lib.decode_batch(self.mode, S.shape[1], _ptr(self.cols), self.L, _ptr(self.logs),
                          self.N, _ptr(self.G), self.Nb, _ptr(self.Gb), _ptr(self.frozen), _ptr(self.piv),
                          _ptr(self.lcmask) if self.lcmask is not None else None,
                          self.nchk, self.cmax, _ptr(self.chk), _ptr(self.active),
                          ns, _ptr(syn), lmax, method, budget,
                          _ptr(out), ow.ctypes.data_as(_I), cert.ctypes.data_as(_I))
        return out.reshape(ns, 2), ow, cert.astype(bool)


def rcm_order(A):
    """Reverse Cuthill-McKee ordering of a graph (small bandwidth)."""
    n = len(A)
    deg = A.sum(1)
    seen, order = set(), []
    for start in np.argsort(deg):
        if start in seen:
            continue
        queue = [int(start)]
        seen.add(int(start))
        while queue:
            v = queue.pop(0)
            order.append(v)
            for u in sorted(np.nonzero(A[v])[0], key=lambda u: deg[u]):
                if int(u) not in seen:
                    seen.add(int(u))
                    queue.append(int(u))
    return order[::-1]


class FastGraphDecoder(_Batched):
    """Algorithm 1/2 in the graph frame, batched in C, with branch and bound."""

    def __init__(self, code, A=None, B=None):
        g = GraphFrameDecoder(code, A, B) if A is not None else GraphFrameDecoder(code)
        n = code.n
        self.n, self.code = n, code
        cols = []
        for i in range(code.m):
            z = np.zeros(n, np.uint8)
            for v_idx, v in enumerate(g.Jc):
                if g.Minv[v_idx, i]:
                    z[v] ^= 1
            cols.append((_words(z)[0], 0))
        logs = []
        k = g.beta.shape[1]
        for a in itertools.product([0, 1], repeat=k):
            z = (g.beta.astype(np.int64) @ np.array(a, np.int64)) % 2 if k else np.zeros(n, int)
            logs.append((_words(z)[0], 0))
        A = g.A
        G = [(_words(A[:, i])[0], 1 << i) for i in range(n)]
        order = rcm_order(A)
        Gb = [G[i] for i in order]
        piv = [(1 << i, 0) for i in order]          # x-bit of S_i lives only on qubit i
        maa = mab = mba = mbb = 0
        for q, M in enumerate(g.inv_maps):
            if M[0, 0]: maa |= 1 << q
            if M[0, 1]: mab |= 1 << q
            if M[1, 0]: mba |= 1 << q
            if M[1, 1]: mbb |= 1 << q
        self._setup(0, cols, logs, G, Gb, piv, [maa, mab, mba, mbb], n)

    def corrections(self, out):
        n = self.n
        res = np.zeros((len(out), 2 * n), np.uint8)
        for q in range(n):
            res[:, q] = (out[:, 0] >> np.uint64(q)) & np.uint64(1)
            res[:, n + q] = (out[:, 1] >> np.uint64(q)) & np.uint64(1)
        return res


class FastCSSDecoder(_Batched):
    """Algorithm 3 (X part: H_X stabilizers, H_Z checks), batched, with branch and bound.
    Gb are the original (local) X generators in the given order."""

    def __init__(self, HX, HZ):
        HX, HZ = np.array(HX, np.uint8), np.array(HZ, np.uint8)
        n = HX.shape[1]
        self.n, self.HX, self.HZ = n, HX, HZ
        R, piv = rref(HX)
        self.R, self.pivots = R, piv

        def red(v):
            v = v.copy()
            for row, p in zip(R, piv):
                if v[p]:
                    v ^= row
            return v

        cols = [_words(red(solve(HZ, np.eye(HZ.shape[0], dtype=np.uint8)[i]))) for i in range(HZ.shape[0])]
        ker = nullspace(HZ)
        logs_v, cur = [], R.copy()
        for v in ker:
            if rank(np.vstack([cur, v])) > cur.shape[0]:
                logs_v.append(red(v))
                cur = np.vstack([cur, v])
        logs = []
        for a in itertools.product([0, 1], repeat=len(logs_v)):
            v = np.zeros(n, np.uint8)
            for aj, l in zip(a, logs_v):
                if aj:
                    v ^= l
            logs.append(_words(v))
        self.kerHX = nullspace(HX)
        G = [_words(r) for r in R]
        Gb = [_words(r) for r in HX]
        self._setup(1, cols, logs, G, Gb, [(0, 0)] * len(Gb), None, n)
        self.set_checks(HZ)

    def corrections(self, out):
        n = self.n
        res = np.zeros((len(out), n), np.uint8)
        for q in range(min(n, 64)):
            res[:, q] = (out[:, 0] >> np.uint64(q)) & np.uint64(1)
        for q in range(64, n):
            res[:, q] = (out[:, 1] >> np.uint64(q - 64)) & np.uint64(1)
        return res

    def failed(self, R):
        return ((np.atleast_2d(R).astype(np.int64) @ self.kerHX.T.astype(np.int64)) % 2).any(axis=1)


class HighsMIP:
    """Minimum-weight decoding as a MIP; the model is built once and only the
    right-hand side changes between syndromes."""

    def __init__(self, Hdet, pauli_n=None):
        Hdet = np.array(Hdet, np.uint8)
        m = Hdet.shape[0]
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        inf = highspy.kHighsInf
        if pauli_n is None:                          # binary: vars e (n), q (m)
            n = Hdet.shape[1]
            nv = n + m
            cost = [1.0] * n + [0.0] * m
            ub = [1.0] * n + [float(n)] * m
            rows = [(list(np.nonzero(Hdet[i])[0]) + [n + i], [1.0] * int(Hdet[i].sum()) + [-2.0]) for i in range(m)]
            self.nout = n
        else:                                        # Pauli: z, x, y (n each), q (m)
            n = pauli_n
            Hz, Hx = Hdet[:, :n], Hdet[:, n:]
            nv = 3 * n + m
            cost = [0.0] * (2 * n) + [1.0] * n + [0.0] * m
            ub = [1.0] * (3 * n) + [float(n)] * m
            rows = []
            for i in range(m):
                idx = [int(j) for j in np.nonzero(Hx[i])[0]] + [n + int(j) for j in np.nonzero(Hz[i])[0]] + [3 * n + i]
                rows.append((idx, [1.0] * (len(idx) - 1) + [-2.0]))
            self.nout = 2 * n
        for j in range(nv):
            h.addVar(0.0, ub[j])
        h.changeColsCost(nv, np.arange(nv, dtype=np.int32), np.array(cost))
        h.changeColsIntegrality(nv, np.arange(nv, dtype=np.int32),
                                np.array([highspy.HighsVarType.kInteger] * nv))
        for idx, val in rows:
            h.addRow(0.0, 0.0, len(idx), np.array(idx, np.int32), np.array(val))
        if pauli_n is not None:
            for i in range(n):
                for src in (i, n + i):                 # y_i - z_i >= 0, y_i - x_i >= 0
                    h.addRow(0.0, inf, 2, np.array([2 * n + i, src], np.int32), np.array([1.0, -1.0]))
        self.h, self.m = h, m

    def decode(self, s):
        sv = np.asarray(s, float)
        self.h.changeRowsBounds(self.m, np.arange(self.m, dtype=np.int32), sv, sv)
        self.h.run()
        x = np.array(self.h.getSolution().col_value)
        return np.round(x[:self.nout]).astype(np.uint8)
