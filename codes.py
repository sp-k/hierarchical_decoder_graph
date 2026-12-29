"""Code definitions used in the numerics."""
import numpy as np

from qec import StabilizerCode, graph_code_H


def pauli_rows(strings):
    n = len(strings[0])
    H = np.zeros((len(strings), 2 * n), np.uint8)
    for r, s in enumerate(strings):
        for q, c in enumerate(s):
            if c in "ZY":
                H[r, q] = 1
            if c in "XY":
                H[r, n + q] = 1
    return H


def five_qubit():
    return StabilizerCode(pauli_rows(["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]), "[[5,1,3]]")


def css_H(HX, HZ):
    HX, HZ = np.array(HX, np.uint8), np.array(HZ, np.uint8)
    n = HX.shape[1]
    top = np.concatenate([np.zeros_like(HX), HX], 1)
    bot = np.concatenate([HZ, np.zeros_like(HZ)], 1)
    return np.concatenate([top, bot])


HAM = np.array([[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]], np.uint8)


def steane():
    return StabilizerCode(css_H(HAM, HAM), "Steane [[7,1,3]]")


def shor_mats():
    HZ = np.zeros((6, 9), np.uint8)
    for b in range(3):
        HZ[2 * b, 3 * b:3 * b + 2] = 1
        HZ[2 * b + 1, 3 * b + 1:3 * b + 3] = 1
    HX = np.zeros((2, 9), np.uint8)
    HX[0, :6] = 1
    HX[1, 3:] = 1
    return HX, HZ


def shor():
    HX, HZ = shor_mats()
    return StabilizerCode(css_H(HX, HZ), "Shor [[9,1,3]]")


def cycle(n):
    A = np.zeros((n, n), np.uint8)
    for i in range(n):
        A[i, (i + 1) % n] = A[(i + 1) % n, i] = 1
    return A


def graph_code(A, B, name):
    H, J, Jc, beta = graph_code_H(A, B)
    c = StabilizerCode(H, name)
    c.A, c.B = np.array(A, np.uint8), np.array(B, np.uint8).reshape(len(A), -1)
    return c


def rotated_surface(d):
    """Rotated surface code: returns (HX, HZ) with qubits on a d x d grid."""
    q = lambda r, c: r * d + c
    HX, HZ = [], []
    for r in range(-1, d):
        for c in range(-1, d):
            cells = [(r + a, c + b) for a in (0, 1) for b in (0, 1)
                     if 0 <= r + a < d and 0 <= c + b < d]
            typ = (r + c) % 2          # checkerboard: 0 -> X, 1 -> Z
            if len(cells) == 4:
                pass
            elif len(cells) == 2:
                # weight-2 boundary checks: X on top/bottom, Z on left/right
                if r in (-1, d - 1) and typ != 0:
                    continue
                if c in (-1, d - 1) and typ != 1:
                    continue
            else:
                continue
            v = np.zeros(d * d, np.uint8)
            for a, b in cells:
                v[q(a, b)] = 1
            (HX if typ == 0 else HZ).append(v)
    return np.array(HX), np.array(HZ)
