"""Triangular 6.6.6 (honeycomb) color code of distance d (Bombin & Martin-Delgado 2006)."""
import numpy as np

NB = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)]


def color666(d, off=0):
    L = 3 * (d - 1) // 2
    pts = [(i, j) for i in range(L + 1) for j in range(L + 1 - i)]
    face = lambda p: (p[0] - p[1]) % 3 == off
    qubits = [p for p in pts if not face(p)]
    qi = {p: k for k, p in enumerate(qubits)}
    H = []
    for p in pts:
        if face(p):
            supp = [qi[(p[0] + a, p[1] + b)] for a, b in NB if (p[0] + a, p[1] + b) in qi]
            if len(supp) >= 4:
                v = np.zeros(len(qubits), np.uint8); v[supp] = 1; H.append(v)
    return np.array(H), qubits
