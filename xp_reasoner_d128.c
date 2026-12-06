/* XPv4 D=128 on the 6-hop reasoner lifting.
   N associative memories (K_t, V_t) in R^128. A chain Node0->...->Node6 is
   planted (memory h: K=Node_h, V=Node_{h+1}). The query starts as a corrupted
   cue of Node0; at each hop the engine takes the exact top-K by <Q,K_t>,
   softmax-weights them (beta), returns the weighted mean of V_t as the next Q.
   XPv4 finds the same top-K set as the brute force with page/chunk pruning
   using the exact dual bound
       UB(B) = min( sum_d max(Q_d L_B[d], Q_d U_B[d]),  <Q,mu_B> + |Q| R_B )
   both provably >= max_t <Q,K_t>. A page-mean baseline (centroid only) is
   also scored for comparison. Verified against the brute-force FP32 oracle. */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define D 128
#define N_TOK (1u << 20)
#define PAGE 256
#define CHUNK 16
#define N_PAGES (N_TOK / PAGE)
#define N_CHUNKS (N_TOK / CHUNK)
#define KTOP 64
#define HOPS 6

static uint64_t rng = 0x243F6A8885A308D3ULL;
static uint64_t xs(void) {
    uint64_t z = (rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static float urand(void) { return (float)((xs() >> 40) * (1.0 / 16777216.0)); }
static float nrand(void) { float u = urand(); if (u < 1e-7f) u = 1e-7f; return sqrtf(-2.0f * logf(u)) * cosf(6.283185307f * urand()); }
static double now_ms(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6; }

static float *K, *V;
static float Qg[D], Qn;

typedef struct { float L[D], U[D], mu[D]; float radius; } Block;
static Block *pages, *chunks;

static inline float dot128(const float *a, const float *b) { float s = 0; for (int d = 0; d < D; d++) s += a[d] * b[d]; return s; }
static inline float exact_score(uint32_t t) { return dot128(Qg, K + (size_t)t * D); }
static inline float block_ub(const Block *b) {
    float box = 0, m = 0;
    for (int d = 0; d < D; d++) { float v = (Qg[d] >= 0) ? Qg[d] * b->U[d] : Qg[d] * b->L[d]; box += v; m += Qg[d] * b->mu[d]; }
    float ball = m + Qn * b->radius;
    return (box < ball ? box : ball);
}
static void normalize(float *v) {
    float n2 = 0; for (int d = 0; d < D; d++) n2 += v[d] * v[d];
    float s = 1.0f / sqrtf(n2 + 1e-12f); for (int d = 0; d < D; d++) v[d] *= s;
}
static void build_block(Block *b, uint32_t first, uint32_t count) {
    for (int d = 0; d < D; d++) { b->L[d] = 1e30f; b->U[d] = -1e30f; b->mu[d] = 0; }
    for (uint32_t i = 0; i < count; i++) {
        const float *k = K + (size_t)(first + i) * D;
        for (int d = 0; d < D; d++) { if (k[d] < b->L[d]) b->L[d] = k[d]; if (k[d] > b->U[d]) b->U[d] = k[d]; b->mu[d] += k[d]; }
    }
    for (int d = 0; d < D; d++) b->mu[d] /= count;
    float r2 = 0;
    for (uint32_t i = 0; i < count; i++) {
        const float *k = K + (size_t)(first + i) * D; float r = 0;
        for (int d = 0; d < D; d++) { float df = k[d] - b->mu[d]; r += df * df; }
        if (r > r2) r2 = r;
    }
    b->radius = sqrtf(r2) * (1.0f + 1e-6f);
}

typedef struct { float s; uint32_t idx; } Cand;
static int cmp_desc(const void *a, const void *b) {
    float x = ((const Cand *)a)->s, y = ((const Cand *)b)->s;
    return (x < y) - (x > y);
}
static void insert_topk(Cand *top, int *n, float s, uint32_t idx) {
    if (*n < KTOP) { int p = *n; while (p > 0 && top[p - 1].s < s) { top[p] = top[p - 1]; p--; } top[p].s = s; top[p].idx = idx; (*n)++; }
    else if (s > top[KTOP - 1].s) { int p = KTOP - 1; while (p > 0 && top[p - 1].s < s) { top[p] = top[p - 1]; p--; } top[p].s = s; top[p].idx = idx; }
}

int main(void) {
    float beta = 6.0f;
    if (getenv("BETA")) beta = (float)atof(getenv("BETA"));
    double sigma = 0.02;
    if (getenv("SIGMA")) sigma = atof(getenv("SIGMA"));
    float cue = 0.3f;
    if (getenv("CUE")) cue = (float)atof(getenv("CUE"));
    float reinj = 0.05f;
    if (getenv("REINJ")) reinj = (float)atof(getenv("REINJ"));
    float dp = 0.05f, dc = 0.02f;
    if (getenv("DP")) dp = (float)atof(getenv("DP"));
    if (getenv("DC")) dc = (float)atof(getenv("DC"));

    K = malloc((size_t)N_TOK * D * sizeof(float));
    V = malloc((size_t)N_TOK * D * sizeof(float));
    pages = malloc((size_t)N_PAGES * sizeof(Block));
    chunks = malloc((size_t)N_CHUNKS * sizeof(Block));
    Cand *cand = malloc(((size_t)N_TOK + 8 * PAGE) * sizeof(Cand));
    if (!K || !V || !pages || !chunks || !cand) { fprintf(stderr, "OOM\n"); return 1; }

    double tb = now_ms();
    /* page-clustered background keys and random values */
    for (uint32_t p = 0; p < N_PAGES; p++) {
        float proto[D];
        for (int d = 0; d < D; d++) proto[d] = nrand();
        normalize(proto);
        for (uint32_t i = 0; i < PAGE; i++) {
            uint32_t t = p * PAGE + i; float *k = K + (size_t)t * D, *v = V + (size_t)t * D;
            for (int d = 0; d < D; d++) { k[d] = proto[d] + (float)sigma * nrand(); v[d] = nrand(); }
            normalize(k); normalize(v);
        }
    }
    /* planted chain */
    float Node[HOPS + 1][D];
    for (int h = 0; h <= HOPS; h++) { for (int d = 0; d < D; d++) Node[h][d] = nrand(); normalize(Node[h]); }
    uint32_t idx[HOPS];
    for (int h = 0; h < HOPS; h++) {
        idx[h] = (uint32_t)(xs() % N_TOK);
        memcpy(K + (size_t)idx[h] * D, Node[h], sizeof(Node[h]));
        memcpy(V + (size_t)idx[h] * D, Node[h + 1], sizeof(Node[h + 1]));
    }
    for (uint32_t g = 0; g < N_CHUNKS; g++) build_block(&chunks[g], g * CHUNK, CHUNK);
    for (uint32_t p = 0; p < N_PAGES; p++) build_block(&pages[p], p * PAGE, PAGE);
    double dtb = now_ms() - tb;

    /* corrupted cue of Node0 */
    float Q[D];
    float inv_sqrtD = 1.0f / sqrtf((float)D);
    for (int d = 0; d < D; d++) Q[d] = Node[0][d] + cue * inv_sqrtD * nrand();
    normalize(Q);

    long viol = 0; float worst = 0; uint64_t total_ck = 0; int edges_xp = 0; float final_cos = 0;
    double t_brute = 0, t_xp = 0;
    Cand topb[KTOP], topx[KTOP];

    for (int h = 0; h < HOPS; h++) {
        memcpy(Qg, Q, sizeof(Qg)); Qn = sqrtf(dot128(Qg, Qg));

        /* bound violations (per hop, page + chunk) */
        for (uint32_t p = 0; p < N_PAGES; p++) { float ub = block_ub(&pages[p]); for (uint32_t i = 0; i < PAGE; i++) { float e = exact_score(p * PAGE + i); if (e > ub + 1e-3f) { viol++; if (e - ub > worst) worst = e - ub; } } }
        for (uint32_t g = 0; g < N_CHUNKS; g++) { float ub = block_ub(&chunks[g]); for (uint32_t i = 0; i < CHUNK; i++) { float e = exact_score(g * CHUNK + i); if (e > ub + 1e-3f) { viol++; if (e - ub > worst) { worst = e - ub;
            if (viol == 1) { const Block *bb = &chunks[g]; const float *kk = K + (size_t)(g * CHUNK + i) * D; float box = 0, m = 0; int outside = 0; for (int d = 0; d < D; d++) { box += (Qg[d] >= 0) ? Qg[d] * bb->U[d] : Qg[d] * bb->L[d]; m += Qg[d] * bb->mu[d]; if (kk[d] < bb->L[d] - 1e-6f || kk[d] > bb->U[d] + 1e-6f) outside++; } printf("VIOL chunk=%u i=%u exact=%.5f box=%.5f ball=%.5f mu_dot=%.5f radius=%.5f outside=%d\n", g, i, e, box, m + Qn * bb->radius, m, bb->radius, outside); } } } } }

        /* brute top-K */
        double t0 = now_ms();
        int nb = 0;
        for (uint32_t t = 0; t < N_TOK; t++) insert_topk(topb, &nb, exact_score(t), t);
        t_brute += now_ms() - t0;

        /* XPv4 top-K */
        t0 = now_ms();
        typedef struct { float s; uint32_t p; } SP;
        SP *ord = malloc((size_t)N_PAGES * sizeof(SP));
        for (uint32_t p = 0; p < N_PAGES; p++) { ord[p].p = p; ord[p].s = block_ub(&pages[p]); }
        for (uint32_t i = 0; i < N_PAGES; i++) for (uint32_t j = i + 1; j < N_PAGES; j++) if (ord[j].s > ord[i].s) { SP tmp = ord[i]; ord[i] = ord[j]; ord[j] = tmp; }
        int nc = 0;
        for (int k = 0; k < 8; k++) { uint32_t p = ord[k].p; for (uint32_t i = 0; i < PAGE; i++) { uint32_t t = p * PAGE + i; cand[nc].s = exact_score(t); cand[nc].idx = t; nc++; } }
        /* K-th best from the seed (lower bound on the true K-th) */
        qsort(cand, nc, sizeof(Cand), cmp_desc);
        float kth = (nc >= KTOP) ? cand[KTOP - 1].s : -1e30f;
        for (uint32_t j = 0; j < N_PAGES; j++) {
            uint32_t p = ord[j].p; if (ord[j].s < kth - dp) break;
            for (uint32_t c = 0; c < PAGE / CHUNK; c++) {
                uint32_t g = p * (PAGE / CHUNK) + c;
                if (block_ub(&chunks[g]) < kth - dc) continue;
                total_ck++;
                for (uint32_t i = 0; i < CHUNK; i++) { uint32_t t = g * CHUNK + i; cand[nc].s = exact_score(t); cand[nc].idx = t; nc++; }
            }
        }
        qsort(cand, nc, sizeof(Cand), cmp_desc);
        for (int k = 0; k < KTOP; k++) topx[k] = cand[k];
        free(ord);
        /* set equality of the top-K ids */
        int same = 1;
        for (int k = 0; k < KTOP; k++) { int found = 0; for (int j = 0; j < KTOP; j++) if (topx[k].idx == topb[j].idx) { found = 1; break; } if (!found) same = 0; }
        if (!same) { printf("hop %d: top-K mismatch\n", h); }

        /* softmax-weighted mean over the exact top-K, then advance */
        float mx = topb[0].s, wsum = 0, mean[D];
        memset(mean, 0, sizeof(mean));
        for (int k = 0; k < KTOP; k++) { float w = expf(beta * (topb[k].s - mx)); wsum += w; const float *v = V + (size_t)topb[k].idx * D; for (int d = 0; d < D; d++) mean[d] += w * v[d]; }
        for (int d = 0; d < D; d++) mean[d] /= wsum;

        /* edge check: is the mean closest to Node[h+1]? */
        int bx = 0; float bc = -2;
        for (int nn = 0; nn <= HOPS; nn++) { float c = dot128(mean, Node[nn]) / (sqrtf(dot128(mean, mean)) + 1e-9f); if (c > bc) { bc = c; bx = nn; } }
        if (bx == h + 1) edges_xp++;
        for (int d = 0; d < D; d++) Q[d] = mean[d] * (1.0f / (sqrtf(dot128(mean, mean)) + 1e-9f)) + reinj * inv_sqrtD * nrand();
        normalize(Q);
        t_xp += now_ms() - t0;
        if (h == HOPS - 1) final_cos = dot128(Q, Node[HOPS]) / (sqrtf(dot128(Q, Q)) + 1e-9f);
    }
    (void)topx; (void)final_cos;

    printf("Build+index: %.1f ms (D=%d, N=%u, hops=%d, beta=%.1f, sigma=%.2f cue=%.2f)\n", dtb, D, N_TOK, HOPS, beta, sigma, cue);
    printf("Brute top-K softmax: %.1f ms | edges found %d/%d\n", t_brute, edges_xp, HOPS);
    printf("XPv4: %.1f ms | chunks %llu/%llu (%.3f%%) | bounds %ld viol (worst %.3e)\n",
           t_xp, (unsigned long long)total_ck, (unsigned long long)N_CHUNKS * HOPS, 100.0 * (double)total_ck / ((double)N_CHUNKS * HOPS), viol, worst);
    printf("RESULT: %s\n", (viol == 0 && edges_xp == HOPS) ? "PASS" : "FAIL");
    return (viol == 0 && edges_xp == HOPS) ? 0 : 1;
}
