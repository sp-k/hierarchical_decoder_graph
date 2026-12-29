#include <stdlib.h>
/* Batched hierarchical decoder with branch-and-bound.
 *
 * Vectors are (lo, hi) pairs of uint64.
 *   mode 0 (Pauli, n <= 64): lo = z-part, hi = x-part, weight = popcount(lo|hi).
 *   mode 1 (binary, n <= 128): weight = popcount(lo) + popcount(hi).
 *
 * Candidates: base(s) ^ L[a] ^ XOR_{i in I} g_i.
 * base(s) = XOR of col[i] over syndrome bits s_i = 1 (precomputed, linear in s).
 *
 * hier : levels 0..lmax over generator list G (pivot structure: weight >= |I|).
 * bnb  : exact depth-first branch and bound over generator list Gb (any order),
 *        started from the incumbent of hier.  Lower bound for a subtree whose
 *        remaining generators are t..N-1: weight on the qubits (bits) that no
 *        remaining generator touches, minimised over a, plus the number of
 *        chosen generators whose exclusive pivot lies outside that set.
 */
#include <stdint.h>
#include <string.h>

typedef struct { uint64_t lo, hi; } v128;

static inline v128 vx(v128 a, v128 b) { v128 r = {a.lo ^ b.lo, a.hi ^ b.hi}; return r; }
static inline int wt(v128 a, int mode) {
    return mode == 0 ? __builtin_popcountll(a.lo | a.hi)
                     : __builtin_popcountll(a.lo) + __builtin_popcountll(a.hi);
}
static inline int wtm(v128 a, v128 m, int mode) {
    return mode == 0 ? __builtin_popcountll((a.lo | a.hi) & m.lo)
                     : __builtin_popcountll(a.lo & m.lo) + __builtin_popcountll(a.hi & m.hi);
}

typedef struct {
    int mode, L;
    const v128 *Lg;                 /* 2^k logical combinations */
    int N; const v128 *G;           /* hierarchical generators (pivot form) */
    int Nb; const v128 *Gb;         /* branch-and-bound generators (spatial order) */
    const v128 *frozen;             /* frozen[t]: bits untouched by Gb[t..Nb-1], t=0..Nb */
    const v128 *piv;                /* exclusive pivot bit of Gb[t] (0 if none) */
    int nchk, cmax; const v128 *chk;  /* detecting checks (mode 1) for the syndrome bound */
    const v128 *active;             /* active[t]: checks touching bits outside frozen[t] */
    v128 syn;
    long long budget, nodes;
    int best; v128 bestv; int aborted;
} ctx_t;

static void hier_run(ctx_t *c, v128 base, int lmax, int *stop_level) {
    int idx[130]; v128 pre[131];
    *stop_level = -1;
    for (int l = 0; l <= lmax; l++) {
        if (l >= c->best || l > c->N) { *stop_level = l; return; }
        for (int t = 0; t < l; t++) idx[t] = t;
        pre[0] = base;
        for (int t = 0; t < l; t++) pre[t + 1] = vx(pre[t], c->G[idx[t]]);
        for (;;) {
            v128 cur = pre[l];
            for (int a = 0; a < c->L; a++) {
                v128 v = vx(cur, c->Lg[a]);
                int w = wt(v, c->mode);
                if (w < c->best) { c->best = w; c->bestv = v; }
            }
            int t = l - 1;
            while (t >= 0 && idx[t] == c->N - l + t) t--;
            if (t < 0) break;
            idx[t]++;
            for (int u = t + 1; u < l; u++) idx[u] = idx[u - 1] + 1;
            for (int u = t; u < l; u++) pre[u + 1] = vx(pre[u], c->G[idx[u]]);
        }
    }
}

static int lower_bound(ctx_t *c, v128 cur, v128 chosen_piv, int t) {
    v128 fz = c->frozen[t];
    int lb = 1 << 30;
    for (int a = 0; a < c->L; a++) {
        v128 v = vx(cur, c->Lg[a]);
        int w = wtm(v, fz, c->mode);
        if (c->nchk) {
            /* each active check whose parity is not yet met needs an error bit outside
               the frozen set; one bit meets at most cmax checks */
            v128 vf = {v.lo & fz.lo, v.hi & fz.hi};
            v128 act = c->active[t];
            int cnt = 0;
            for (int q = 0; q < 2; q++) {
                uint64_t aw = q ? act.hi : act.lo;
                while (aw) {
                    int b = __builtin_ctzll(aw); aw &= aw - 1;
                    int ci = 64 * q + b;
                    v128 m = c->chk[ci];
                    int par = (__builtin_popcountll(m.lo & vf.lo) + __builtin_popcountll(m.hi & vf.hi)) & 1;
                    int sb = ci < 64 ? (c->syn.lo >> ci) & 1 : (c->syn.hi >> (ci - 64)) & 1;
                    cnt += par ^ sb;
                }
            }
            w += (cnt + c->cmax - 1) / c->cmax;
        }
        if (w < lb) lb = w;
    }
    v128 outside = {chosen_piv.lo & ~fz.lo, chosen_piv.hi & ~fz.hi};
    return lb + __builtin_popcountll(outside.lo) + __builtin_popcountll(outside.hi);
}

static void bnb_rec(ctx_t *c, v128 cur, v128 cp, int t) {
    for (int j = t; j < c->Nb; j++) {
        if (++c->nodes > c->budget) { c->aborted = 1; return; }
        v128 nv = vx(cur, c->Gb[j]);
        v128 ncp = {cp.lo | c->piv[j].lo, cp.hi | c->piv[j].hi};
        for (int a = 0; a < c->L; a++) {
            v128 v = vx(nv, c->Lg[a]);
            int w = wt(v, c->mode);
            if (w < c->best) { c->best = w; c->bestv = v; }
        }
        if (j + 1 < c->Nb && lower_bound(c, nv, ncp, j + 1) < c->best) {
            bnb_rec(c, nv, ncp, j + 1);
            if (c->aborted) return;
        }
    }
}

/* Decode nsyn syndromes (each given as 2 words of bits, m <= 128).
 * method: 0 = hierarchical up to lmax only; 1 = hierarchical up to lmax, then
 * branch and bound (exact unless the node budget is exceeded).
 * LC back-transform masks (mode 0): z' = (z&maa)^(x&mab), x' = (z&mba)^(x&mbb).
 * Outputs: out[2*i], out[2*i+1] = correction; ow[i] = weight; cert[i] = 1 if
 * minimum weight is certified.                                               */
void decode_batch(int mode, int m, const uint64_t *cols,
                  int L, const uint64_t *Lg,
                  int N, const uint64_t *G,
                  int Nb, const uint64_t *Gb, const uint64_t *frozen, const uint64_t *piv,
                  const uint64_t *lcmask,
                  int nchk, int cmax, const uint64_t *chk, const uint64_t *active,
                  int nsyn, const uint64_t *syn, int lmax, int method, long long budget,
                  uint64_t *out, int *ow, int *cert)
{
    ctx_t c;
    c.mode = mode; c.L = L; c.Lg = (const v128 *)Lg;
    c.N = N; c.G = (const v128 *)G; c.Nb = Nb; c.Gb = (const v128 *)Gb;
    c.frozen = (const v128 *)frozen; c.piv = (const v128 *)piv; c.budget = budget;
    c.nchk = nchk; c.cmax = cmax; c.chk = (const v128 *)chk; c.active = (const v128 *)active;
    const v128 *C = (const v128 *)cols;
    for (int s = 0; s < nsyn; s++) {
        v128 base = {0, 0};
        uint64_t w0 = syn[2 * s], w1 = syn[2 * s + 1];
        c.syn.lo = w0; c.syn.hi = w1;
        while (w0) { int b = __builtin_ctzll(w0); base = vx(base, C[b]); w0 &= w0 - 1; }
        while (w1) { int b = __builtin_ctzll(w1); base = vx(base, C[64 + b]); w1 &= w1 - 1; }
        c.best = 1 << 30; c.bestv = base; c.nodes = 0; c.aborted = 0;
        int stop;
        hier_run(&c, base, lmax, &stop);
        int certified = stop >= 0;
        if (method == 1 && !certified) {
            /* local search on the incumbent: flip single generators while it helps */
            int improved = 1;
            while (improved) {
                improved = 0;
                for (int j = 0; j < Nb; j++) {
                    v128 v = vx(c.bestv, c.Gb[j]);
                    int w = wt(v, mode);
                    if (w < c.best) { c.best = w; c.bestv = v; improved = 1; }
                }
            }
            v128 zero = {0, 0};
            if (Nb > 0 && lower_bound(&c, base, zero, 0) < c.best) bnb_rec(&c, base, zero, 0);
            certified = !c.aborted;
        }
        v128 r = c.bestv;
        if (mode == 0 && lcmask) {
            uint64_t z = r.lo, x = r.hi;
            r.lo = (z & lcmask[0]) ^ (x & lcmask[1]);
            r.hi = (z & lcmask[2]) ^ (x & lcmask[3]);
        }
        out[2 * s] = r.lo; out[2 * s + 1] = r.hi;
        ow[s] = c.best; cert[s] = certified;
    }
}

/* ---- single-syndrome interface: the code data is stored once by decoder_init, so each
   call passes only the syndrome (used to time decoders one syndrome at a time) ---- */
typedef struct {
    int mode, m, L, N, Nb, nchk, cmax;
    const uint64_t *cols, *Lg, *G, *Gb, *frozen, *piv, *lcmask, *chk, *active;
} dec_t;

void *decoder_init(int mode, int m, const uint64_t *cols, int L, const uint64_t *Lg,
                   int N, const uint64_t *G, int Nb, const uint64_t *Gb, const uint64_t *frozen,
                   const uint64_t *piv, const uint64_t *lcmask, int nchk, int cmax,
                   const uint64_t *chk, const uint64_t *active)
{
    dec_t *d = (dec_t *)malloc(sizeof(dec_t));
    d->mode = mode; d->m = m; d->cols = cols; d->L = L; d->Lg = Lg; d->N = N; d->G = G;
    d->Nb = Nb; d->Gb = Gb; d->frozen = frozen; d->piv = piv; d->lcmask = lcmask;
    d->nchk = nchk; d->cmax = cmax; d->chk = chk; d->active = active;
    return d;
}

void decoder_free(void *p) { free(p); }

void decode_single(void *p, uint64_t lo, uint64_t hi, int lmax, int method, long long budget,
                   uint64_t *out, int *ow, int *cert)
{
    const dec_t *d = (const dec_t *)p;
    uint64_t syn[2] = {lo, hi};
    decode_batch(d->mode, d->m, d->cols, d->L, d->Lg, d->N, d->G, d->Nb, d->Gb, d->frozen, d->piv,
                 d->lcmask, d->nchk, d->cmax, d->chk, d->active, 1, syn, lmax, method, budget,
                 out, ow, cert);
}
