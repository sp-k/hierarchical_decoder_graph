/* Hierarchical enumeration core.
 * Candidates: base ^ L[a] ^ (XOR of g_i, i in I), |I| = level.
 * Vectors are (lo, hi) pairs of uint64.
 * mode 0 (Pauli, n<=64): lo = z-part, hi = x-part, weight = popcount(lo|hi).
 * mode 1 (binary, n<=128): weight = popcount(lo)+popcount(hi).
 * Every candidate at level l has weight >= l, so the search stops once
 * l >= best weight. Best-so-far after each level 0..lmax is written to
 * out_lo/out_hi/out_w (index = level).                                    */
#include <stdint.h>

static inline int wt(uint64_t lo, uint64_t hi, int mode) {
    return mode == 0 ? __builtin_popcountll(lo | hi)
                     : __builtin_popcountll(lo) + __builtin_popcountll(hi);
}

int hier(int N, const uint64_t *glo, const uint64_t *ghi,
         int L, const uint64_t *llo, const uint64_t *lhi,
         uint64_t blo, uint64_t bhi, int lmax, int mode,
         uint64_t *out_lo, uint64_t *out_hi, int *out_w)
{
    int best = 1 << 30; uint64_t bl = 0, bh = 0;
    int idx[130]; uint64_t plo[131], phi[131];
    int stop_level = -1;
    for (int l = 0; l <= lmax; l++) {
        if (stop_level < 0 && l <= N && l < best) {
            /* enumerate combinations of size l */
            for (int t = 0; t < l; t++) idx[t] = t;
            plo[0] = blo; phi[0] = bhi;
            for (int t = 0; t < l; t++) { plo[t+1] = plo[t] ^ glo[idx[t]]; phi[t+1] = phi[t] ^ ghi[idx[t]]; }
            for (;;) {
                uint64_t clo = plo[l], chi = phi[l];
                for (int a = 0; a < L; a++) {
                    int w = wt(clo ^ llo[a], chi ^ lhi[a], mode);
                    if (w < best) { best = w; bl = clo ^ llo[a]; bh = chi ^ lhi[a]; }
                }
                /* next combination */
                int t = l - 1;
                while (t >= 0 && idx[t] == N - l + t) t--;
                if (t < 0) break;
                idx[t]++;
                for (int u = t + 1; u < l; u++) idx[u] = idx[u-1] + 1;
                for (int u = t; u < l; u++) { plo[u+1] = plo[u] ^ glo[idx[u]]; phi[u+1] = phi[u] ^ ghi[idx[u]]; }
            }
        } else if (stop_level < 0) stop_level = l;
        out_lo[l] = bl; out_hi[l] = bh; out_w[l] = best;
    }
    return stop_level; /* level at which the stopping rule fired, -1 if never */
}
