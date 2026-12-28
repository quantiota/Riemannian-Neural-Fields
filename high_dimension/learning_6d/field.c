/* The neuron density in D dimensions and the geodesic on its mesh, for the 6D run.

   noise_nd: simplex noise in D dimensions, the construction of noise5 in quantiota/noise@simplex5d (skew F, unskew G,
   the simplex traversed by the order of the coordinates, gradients with one zero and D - 1 entries +-1, kernel 0.7 - r^2).
   D = 5 uses its gradient index (& 0x4F) and its factor 10; D = 6 has 6 * 2^5 = 192 gradients, index modulo 192. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "perm.h"
#define N 15
#define M 33                                  /* the half-integer positions, one cell beyond the border */
typedef long long ll;

float noise_nd(int D, const float *x, float factor) {
    float F = (sqrtf(D + 1.0f) - 1) / D, G = (1 - 1 / sqrtf(D + 1.0f)) / D, s = 0, t = 0, x0[8], total = 0;
    int cell[8], rank[8] = {0};
    for (int a = 0; a < D; a++) s += x[a];
    s *= F;
    for (int a = 0; a < D; a++) { float f = floorf(x[a] + s); cell[a] = (int)f; t += f; }
    t *= G;
    for (int a = 0; a < D; a++) x0[a] = x[a] - (cell[a] - t);
    for (int a = 0; a < D; a++) for (int b = a + 1; b < D; b++) { if (x0[a] > x0[b]) rank[a]++; else rank[b]++; }
    for (int c = 0; c <= D; c++) {                                          /* the D + 1 corners of the simplex */
        float y[8], r = 0.7f; int h = 0;
        for (int a = 0; a < D; a++) { y[a] = x0[a] - (rank[a] >= D - c) + c * G; r -= y[a] * y[a]; }
        if (r < 0) continue;
        for (int a = D - 1; a >= 0; a--) h = PERM[(cell[a] & 255) + (rank[a] >= D - c) + h];
        h = D == 5 ? (h & 0x4F) : h % (D << (D - 1));
        int zero = h >> (D - 1), bits = h & ((1 << (D - 1)) - 1), k = D - 2; float dot = 0;
        for (int a = 0; a < D; a++) if (a != zero) { dot += (bits >> k & 1) ? -y[a] : y[a]; k--; }
        r *= r; total += r * r * dot;
    }
    return factor * total;
}
void noise_many(int D, ll n, const float *x, float factor, float *out) {
#pragma omp parallel for num_threads(16)
    for (ll i = 0; i < n; i++) out[i] = noise_nd(D, x + i * D, factor);
}

static int D, NV; static ll NN; static float *DRHO, *DENS; static int STR[8];
static double *C, *DIST; static int *PRED;
static ll ipow(int b, int e) { ll r = 1; while (e--) r *= b; return r; }

/* the density part of every edge (centred difference at the midpoint, one cell), and the density at the nodes */
void build(int dim, float factor, double dx, const double *given) {
    D = dim; NN = ipow(N, D); NV = 1 << D; ll MM = ipow(M, D), hs[8];
    for (int a = 0; a < D; a++) { STR[a] = ipow(N, a); hs[a] = ipow(M, a); }
    float *rho = malloc(MM * sizeof(float));
#pragma omp parallel for num_threads(16) schedule(static)
    for (ll q = 0; q < MM; q++) {
        if (given) { rho[q] = given[q]; continue; }
        float x[8]; ll u = q;
        for (int a = 0; a < D; a++) { x[a] = (float)((-1 + 0.5 * (u % M)) * dx); u /= M; }
        rho[q] = 100.0 * (1 + 0.5 * noise_nd(D, x, factor));
    }
    DRHO = malloc(NN * NV * sizeof(float)); DENS = malloc(NN * sizeof(float));
    C = malloc(NN * 8); DIST = malloc(NN * 8); PRED = malloc(NN * 4);
#pragma omp parallel for num_threads(16) schedule(static)
    for (ll i = 0; i < NN; i++) {
        int x[8]; ll u = i, base = 0;
        for (int a = 0; a < D; a++) { x[a] = u % N; u /= N; base += 2 * (x[a] + 1) * hs[a]; }
        DENS[i] = rho[base]; C[i] = 0;
        for (int v = 0; v < NV; v++) {
            ll m = base; double d = 0; int ok = v > 0;
            for (int a = 0; a < D; a++) if (v >> a & 1) { m += hs[a]; if (x[a] == N - 1) ok = 0; }
            if (ok) for (int a = 0; a < D; a++) if (v >> a & 1) d += ((double)rho[m + 2 * hs[a]] - rho[m - 2 * hs[a]]) / 2;
            DRHO[i * NV + v] = ok ? (float)d : NAN;
        }
    }
    free(rho);
}
void nodes(float *out) { memcpy(out, DENS, NN * sizeof(float)); }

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
/* Dijkstra on ds - C(i) + C(j): the exact geodesic, since C (distance to the end without entropy) is a lower bound.
   Stops at the node `end`, or at the first node with at most `thr` neurons if end < 0. Returns the end; *count: nodes settled. */
int search(int start, int end, float thr, double limit, const double *H, int *path, int *len, double *length, ll *count) {
#pragma omp parallel for num_threads(8)
    for (ll i = 0; i < NN; i++) DIST[i] = INFINITY;
    hn = 0; *count = 0; DIST[start] = 0; PRED[start] = -1; push(C[start], start);
    while (hn) {
        Item it = pop(); int i = it.v; double di = DIST[i];
        if (it.f > di + C[i] + 1e-12) continue;
        ++*count;
        if (i == end || (end < 0 && thr > 0 && rintf(DENS[i]) <= thr)) {
            int n = 0; for (int q = i; q >= 0; q = PRED[q]) path[n++] = q;
            for (int a = 0; a < n / 2; a++) { int s = path[a]; path[a] = path[n - 1 - a]; path[n - 1 - a] = s; }
            *len = n; *length = di; return i;
        }
        int up = 0, down = 0; ll u = i;
        for (int a = 0; a < D; a++) { int x = u % N; u /= N; up |= (x < N - 1) << a; down |= (x > 0) << a; }
        for (int sgn = 1; sgn >= -1; sgn -= 2) {
            int can = sgn > 0 ? up : down;
            for (int v = can; v; v = (v - 1) & can) {
                int o = 0; for (int w = v; w; w &= w - 1) o += STR[__builtin_ctz(w)];
                int j = i + sgn * o; double dr = DRHO[(ll)(sgn > 0 ? i : j) * NV + v], dh = H ? H[j] - H[i] : 0;
                double d = di + sqrt(dh * dh + dr * dr + __builtin_popcount(v));
                if (d < DIST[j] && d + C[j] <= limit) { DIST[j] = d; PRED[j] = i; push(d + C[j], j); }
            }
        }
    }
    return -1;
}
/* C = the distance to the end without entropy, up to `limit` */
void bound(int end, double limit) {
    int p[4096], l; double L; ll c;
    for (ll i = 0; i < NN; i++) C[i] = 0;
    search(end, -1, 0, limit, 0, p, &l, &L, &c);
    for (ll i = 0; i < NN; i++) C[i] = DIST[i] < limit ? DIST[i] : limit;
}
/* the density part and |dx|^2 of the edge a -> b */
void edge(int a, int b, double *dr, double *sp) {
    int i = a, j = b, v = 0, s = 0;
    for (int k = 0; k < D; k++) { int d = j % N - i % N; if (d) { v |= 1 << k; s += d; } i /= N; j /= N; }
    *dr = DRHO[(ll)(s > 0 ? a : b) * NV + v]; *sp = __builtin_popcount(v);
}
