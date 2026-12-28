/* The neuron density in DIM dimensions and the exact geodesic on its mesh, when the edges do not fit in memory (7D).

   noise_nd: as in ../learning_6d/field.c (the construction of snoise5). In 7D there are 7 * 2^6 = 448 gradients and the table PERM
   gives 256 values: a second pass through PERM, with another first value, completes the index.

   The geodesic: W8 holds a lower bound of the length of every edge, ds rounded down to a quarter of a bit, one byte.
   LB = the distance to the end with these lengths: a lower bound of the exact distance. The search (Dijkstra on
   ds - LB(i) + LB(j)) uses the exact ds, computed at the nodes it reaches: its result is exact. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "perm.h"
#define D DIM
#define N 15
#define NV (1 << D)
#define Q 4                                        /* units per bit */
typedef long long ll; typedef unsigned char u8; typedef unsigned short u16;

static float FACTOR; static double DX;
static inline float noise_nd(const float *x) {
    const float F = (sqrtf(D + 1.0f) - 1) / D, G = (1 - 1 / sqrtf(D + 1.0f)) / D; float s = 0, t = 0, x0[D], total = 0;
    int cell[D], rank[D] = {0};
    for (int a = 0; a < D; a++) s += x[a];
    s *= F;
    for (int a = 0; a < D; a++) { float f = floorf(x[a] + s); cell[a] = (int)f; t += f; }
    t *= G;
    for (int a = 0; a < D; a++) x0[a] = x[a] - (cell[a] - t);
    for (int a = 0; a < D; a++) for (int b = a + 1; b < D; b++) { int g = x0[a] > x0[b]; rank[a] += g; rank[b] += !g; }
    for (int c = 0; c <= D; c++) {
        float y[D], r = 0.7f;
        for (int a = 0; a < D; a++) y[a] = x0[a] - (rank[a] >= D - c) + c * G;
        for (int a = 0; a < D; a++) r -= y[a] * y[a];
        if (r < 0) continue;
        int h = 0, h2 = 101;
        for (int a = D - 1; a >= 0; a--) h = PERM[(cell[a] & 255) + (rank[a] >= D - c) + h];
        if (D == 5) h &= 0x4F;
        else if (D == 6) h %= 192;
        else { for (int a = D - 1; a >= 0; a--) h2 = PERM[(cell[a] & 255) + (rank[a] >= D - c) + h2]; h = (h + 256 * h2) % (D << (D - 1)); }
        int zero = h >> (D - 1), bits = h & ((1 << (D - 1)) - 1), k = D - 2; float dot = 0;
        for (int a = 0; a < D; a++) if (a != zero) { dot += (bits >> k & 1) ? -y[a] : y[a]; k--; }
        r *= r; total += r * r * dot;
    }
    return FACTOR * total;
}
void noise_many(ll n, const float *x, float factor, float *out) {
    FACTOR = factor;
#pragma omp parallel for
    for (ll i = 0; i < n; i++) out[i] = noise_nd(x + i * D);
}
static inline float rho_half(const int *h) {         /* the density at a point given in half cells */
    float x[D]; for (int a = 0; a < D; a++) x[a] = (float)(0.5 * h[a] * DX);
    return 100.0 * (1 + 0.5 * noise_nd(x));
}

static ll NN; static int STR[D]; static float *DENS; static u8 *W8; static u16 *LB;
static double *DIST; static int *PRED, *SLOT; static int nslot, cslot; static double *CACHE;
static int *TOUCH; static ll nt, ct;
static inline void coord(ll i, int *x) { for (int a = 0; a < D; a++) { x[a] = i % N; i /= N; } }

double build(float factor, double dx) {
    FACTOR = factor; DX = dx; NN = 1; for (int a = 0; a < D; a++) { STR[a] = NN; NN *= N; }
    DENS = malloc(NN * 4); W8 = malloc(NN * NV); LB = malloc(NN * 2); DIST = malloc(NN * 8); PRED = malloc(NN * 4); SLOT = malloc(NN * 4);
#pragma omp parallel for
    for (ll i = 0; i < NN; i++) { int x[D], h[D]; coord(i, x); for (int a = 0; a < D; a++) h[a] = 2 * x[a]; DENS[i] = rho_half(h); DIST[i] = INFINITY; SLOT[i] = -1; }
    ll RM = 1; for (int a = 0; a < D; a++) RM *= N + 1;
    float *R = malloc(RM * 4); double top = 0;
    for (int v = 1; v < NV; v++) {                   /* one class of edges at a time: R(i) = the density at i + v/2 */
        ll st[D], n = 1; int sz[D];                  /* along the axes of v: i from -1 to N - 1 */
        for (int a = 0; a < D; a++) { sz[a] = N + (v >> a & 1); st[a] = n; n *= sz[a]; }
#pragma omp parallel for
        for (ll q = 0; q < n; q++) { int h[D]; ll u = q; for (int a = 0; a < D; a++) { int e = v >> a & 1; h[a] = 2 * ((int)(u % sz[a]) - e) + e; u /= sz[a]; } R[q] = rho_half(h); }
        int m = __builtin_popcount(v);
#pragma omp parallel for reduction(max:top)
        for (ll i = 0; i < NN; i++) {
            int x[D], ok = 1; ll q = 0; coord(i, x);
            for (int a = 0; a < D; a++) { int e = v >> a & 1; q += (x[a] + e) * st[a]; if (e && x[a] == N - 1) ok = 0; }
            if (!ok) { W8[i * NV + v] = 255; continue; }
            double d = 0; for (int a = 0; a < D; a++) if (v >> a & 1) d += ((double)R[q + st[a]] - R[q - st[a]]) / 2;
            double w = sqrt(d * d + m); if (w > top) top = w;
            w = floor(w * Q - 1e-3); W8[i * NV + v] = w > 254 ? 254 : w;
        }
    }
    free(R); return top;
}
void nodes(float *out) { memcpy(out, DENS, NN * 4); }

/* LB: the distance to `end` (or to the nearest node with at most thr neurons, if end < 0), with the rounded lengths, up to
   `pad` units beyond the start. Every length is at least Q - 1 units, so the nodes of Q - 1 successive levels are independent. */
int lower_bound(int end, float thr, int start, int pad) {
    ll far = 0;
#pragma omp parallel for
    for (ll i = 0; i < NN; i++) LB[i] = (end >= 0 ? i == end : rintf(DENS[i]) <= thr) ? 0 : 65535;
    int s = 0;
    for (;; s += Q - 1) {
#pragma omp parallel for schedule(dynamic, 20000)
        for (ll i = 0; i < NN; i++) {
            int li = __atomic_load_n(&LB[i], __ATOMIC_RELAXED);
            if (li < s || li >= s + Q - 1) continue;
            int x[D], up = 0, down = 0; coord(i, x);
            for (int a = 0; a < D; a++) { up |= (x[a] < N - 1) << a; down |= (x[a] > 0) << a; }
            for (int sg = 1; sg >= -1; sg -= 2) { int can = sg > 0 ? up : down;
                for (int v = can; v; v = (v - 1) & can) {
                    int o = 0; for (int w = v; w; w &= w - 1) o += STR[__builtin_ctz(w)];
                    ll j = i + sg * o; u16 old = __atomic_load_n(&LB[j], __ATOMIC_RELAXED);
                    if (old <= li + Q - 1) continue;
                    u16 nw = li + W8[(sg > 0 ? i : j) * NV + v];
                    while (nw < old && !__atomic_compare_exchange_n(&LB[j], &old, nw, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
                } }
        }
        if (LB[start] < s + Q - 1 && s > LB[start] + pad) break;
    }
    s += Q - 1;
#pragma omp parallel for reduction(+:far)
    for (ll i = 0; i < NN; i++) if (LB[i] > s) { LB[i] = s; far++; }
    return NN - far;
}

static double drho_exact(const int *x, int v) {      /* the density part of the edge x -> x + v */
    int h[D]; double d = 0; for (int a = 0; a < D; a++) h[a] = 2 * x[a] + (v >> a & 1);
    for (int a = 0; a < D; a++) if (v >> a & 1) { h[a] += 2; float p = rho_half(h); h[a] -= 4; float m = rho_half(h); h[a] += 2; d += ((double)p - m) / 2; }
    return (float)d;
}
static double *around(int i) {                       /* the density part of the edges of node i: v up, NV + v down; kept */
    if (SLOT[i] < 0) {
        if (nslot == cslot) { cslot = cslot ? 2 * cslot : 4096; CACHE = realloc(CACHE, (ll)cslot * 2 * NV * 8); }
        SLOT[i] = nslot++; double *c = CACHE + (ll)SLOT[i] * 2 * NV; int x[D]; coord(i, x);
#pragma omp parallel for num_threads(8)
        for (int q = 0; q < 2 * NV; q++) {
            int v = q & (NV - 1), y[D], ok = v > 0;
            for (int a = 0; a < D; a++) { int e = v >> a & 1; y[a] = x[a] - (q >= NV ? e : 0); if (y[a] < 0 || y[a] + e > N - 1) ok = 0; }
            c[q] = ok ? drho_exact(y, v) : NAN;
        }
    }
    return CACHE + (ll)SLOT[i] * 2 * NV;
}
typedef struct { double f; int v; } Item;
static Item *HEAP; static ll hn, hcap;
static void push(double f, int v) {
    if (hn == hcap) { hcap = hcap ? 2 * hcap : 1 << 20; HEAP = realloc(HEAP, hcap * sizeof(Item)); }
    ll i = hn++; while (i && HEAP[(i - 1) / 2].f > f) { HEAP[i] = HEAP[(i - 1) / 2]; i = (i - 1) / 2; }
    HEAP[i].f = f; HEAP[i].v = v;
}
static Item pop(void) {
    Item top = HEAP[0], last = HEAP[--hn]; ll i = 0, c;
    while ((c = 2 * i + 1) < hn) { if (c + 1 < hn && HEAP[c + 1].f < HEAP[c].f) c++; if (HEAP[c].f >= last.f) break; HEAP[i] = HEAP[c]; i = c; }
    HEAP[i] = last; return top;
}
int search(int start, int end, float thr, double limit, const double *H, int *path, int *len, double *length, ll *count) {
    for (ll q = 0; q < nt; q++) DIST[TOUCH[q]] = INFINITY;
    nt = 0; hn = 0; *count = 0;
#define TOUCHED(j) do { if (nt == ct) { ct = ct ? 2 * ct : 1 << 16; TOUCH = realloc(TOUCH, ct * 4); } TOUCH[nt++] = j; } while (0)
    TOUCHED(start); DIST[start] = 0; PRED[start] = -1; push((double)LB[start] / Q, start);
    while (hn) {
        Item it = pop(); int i = it.v; double di = DIST[i];
        if (it.f > di + (double)LB[i] / Q + 1e-12) continue;
        ++*count;
        if (i == end || (end < 0 && rintf(DENS[i]) <= thr)) {
            int n = 0; for (int q = i; q >= 0; q = PRED[q]) path[n++] = q;
            for (int a = 0; a < n / 2; a++) { int s = path[a]; path[a] = path[n - 1 - a]; path[n - 1 - a] = s; }
            *len = n; *length = di; return i;
        }
        double *c = around(i);
        for (int q = 0; q < 2 * NV; q++) if (c[q] == c[q]) {
            int v = q & (NV - 1), o = 0; for (int w = v; w; w &= w - 1) o += STR[__builtin_ctz(w)];
            int j = q < NV ? i + o : i - o; double dh = H ? H[j] - H[i] : 0;
            double d = di + sqrt(dh * dh + c[q] * c[q] + __builtin_popcount(v)), f = d + (double)LB[j] / Q;
            if (d < DIST[j] && f <= limit) { if (DIST[j] == INFINITY) TOUCHED(j); DIST[j] = d; PRED[j] = i; push(f, j); }
        }
    }
    return -1;
}
void edge(int a, int b, double *dr, double *sp) {
    int x[D], y[D], v = 0, s = 0; coord(a, x); coord(b, y);
    for (int k = 0; k < D; k++) if (x[k] != y[k]) { v |= 1 << k; s += y[k] - x[k]; }
    *dr = around(a)[(s > 0 ? 0 : NV) + v]; *sp = __builtin_popcount(v);
}
