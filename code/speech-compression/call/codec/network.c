/* See network.h. Plain float32 with 4-wide vectors (WebAssembly SIMD, NEON, SSE through the
 * compiler's vector types); the weights travel as 4-bit integers and are expanded once, here. */
#include "network.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef float v4 __attribute__((vector_size(16), aligned(4)));

enum { D0 = 128, D1 = 256, D2 = 512, T0 = 20, T1 = 4, L1 = 80, L2 = 250, HEAD = 64 };
enum { PANEL = 32 }; /* outputs computed together: 8 vectors */

/* y = x W^T + b. W is stored in panels of 32 outputs: w[panel][input][32]. */
typedef struct {
    int in, out, panels;
    float *w, *b;
} Linear;

typedef struct {
    float *w, *b;
} Norm;

typedef struct {
    Norm norm;
    Linear a, b;
} Conv;

typedef struct {
    Norm n1, n2;
    Linear qkv, o, a, b;
} Attention;

struct Network {
    int blk;
    float *pos0, *pos1;
    Linear inp, cin1, cin2, d1, d2, u2, u1, head;
    Norm norm;
    Conv c[4];
    Attention a1[2], a2[2];
};

/* Keys and values of the last L steps: rows are appended; when the buffer is full the last
 * L move to its start. */
typedef struct {
    int D, L, cap, end, filled;
    float *k, *v;
} Cache;

struct NetworkState {
    float last[4][D0];
    Cache a1[2], a2[2];
};

/* -------------------------------------------------------------------------------------
 * Layers
 * ------------------------------------------------------------------------------------- */
static void linear(const Linear *l, const float *x, int rows, float *y) {
    for (int r = 0; r < rows; r++, x += l->in, y += l->out)
        for (int p = 0; p < l->panels; p++) {
            const float *w = l->w + (size_t)p * l->in * PANEL;
            v4 s[PANEL / 4];
            float out[PANEL];
            memcpy(s, l->b + p * PANEL, sizeof s);
            for (int i = 0; i < l->in; i++, w += PANEL) {
                v4 v = {x[i], x[i], x[i], x[i]};
                const v4 *q = (const v4 *)w;
                s[0] += v * q[0], s[1] += v * q[1], s[2] += v * q[2], s[3] += v * q[3];
                s[4] += v * q[4], s[5] += v * q[5], s[6] += v * q[6], s[7] += v * q[7];
            }
            int n = l->out - p * PANEL;
            memcpy(out, s, sizeof s);
            memcpy(y + p * PANEL, out, sizeof(float) * (n < PANEL ? n : PANEL));
        }
}

static void norm(const Norm *l, const float *x, int rows, int D, float *y) {
    for (int r = 0; r < rows; r++, x += D, y += D) {
        float mean = 0, var = 0;
        for (int i = 0; i < D; i++) mean += x[i];
        mean /= D;
        for (int i = 0; i < D; i++) var += (x[i] - mean) * (x[i] - mean);
        float k = 1 / sqrtf(var / D + 1e-5f);
        for (int i = 0; i < D; i++) y[i] = (x[i] - mean) * k * l->w[i] + l->b[i];
    }
}

/* x Phi(x) from a table of Phi on [-6, 6], linear in between (error below 1e-7). */
#define GELU_STEPS 8192
static float phi[GELU_STEPS + 2];
static void gelu(float *x, int n) {
    const float scale = GELU_STEPS / 12.0f;
    for (int i = 0; i < n; i++) {
        float v = x[i], t = (v + 6) * scale;
        if (!(t > 0)) x[i] = 0;
        else if (t < GELU_STEPS) {
            int j = (int)t;
            x[i] = v * (phi[j] + (t - j) * (phi[j + 1] - phi[j]));
        }
    }
}

static float dot(const float *a, const float *b, int n) {
    v4 s = {0}, t = {0};
    for (int i = 0; i < n; i += 8) {
        s += *(const v4 *)(a + i) * *(const v4 *)(b + i);
        t += *(const v4 *)(a + i + 4) * *(const v4 *)(b + i + 4);
    }
    s += t;
    return s[0] + s[1] + s[2] + s[3];
}

/* Residual block over this 1 ms step and the one before; last: the past's normed step. */
static void conv(const Conv *c, float *x, float *last) {
    float n[T0 * D0], both[T0 * 2 * D0], h[T0 * 2 * D0], y[T0 * D0];
    norm(&c->norm, x, T0, D0, n);
    for (int t = 0; t < T0; t++) {
        memcpy(both + t * 2 * D0, n + t * D0, sizeof(float) * D0);
        memcpy(both + t * 2 * D0 + D0, t ? n + (t - 1) * D0 : last, sizeof(float) * D0);
    }
    memcpy(last, n + (T0 - 1) * D0, sizeof(float) * D0);
    linear(&c->a, both, T0, h);
    gelu(h, T0 * 2 * D0);
    linear(&c->b, h, T0, y);
    for (int i = 0; i < T0 * D0; i++) x[i] += y[i];
}

/* Transformer block over T new steps and the cached ones. */
static void attention(const Attention *m, float *x, int T, Cache *c) {
    int D = c->D, heads = D / HEAD;
    float n[T1 * D1 > D2 ? T1 * D1 : D2], qkv[3 * (T1 * D1 > D2 ? T1 * D1 : D2)], w[L2 + T1];
    float mix[T1 * D1 > D2 ? T1 * D1 : D2], h[4 * (T1 * D1 > D2 ? T1 * D1 : D2)];
    norm(&m->n1, x, T, D, n);
    linear(&m->qkv, n, T, qkv);

    if (c->end + T > c->cap) { /* keep the last L steps */
        size_t from = (size_t)(c->end - c->L) * D, size = sizeof(float) * c->L * D;
        memmove(c->k, c->k + from, size);
        memmove(c->v, c->v + from, size);
        c->end = c->L;
    }
    for (int t = 0; t < T; t++) {
        memcpy(c->k + (size_t)(c->end + t) * D, qkv + t * 3 * D + D, sizeof(float) * D);
        memcpy(c->v + (size_t)(c->end + t) * D, qkv + t * 3 * D + 2 * D, sizeof(float) * D);
    }
    int past = c->filled, S = past + T;
    const float *k0 = c->k + (size_t)(c->end - past) * D, *v0 = c->v + (size_t)(c->end - past) * D;

    for (int t = 0; t < T; t++)
        for (int g = 0; g < heads; g++) {
            const float *q = qkv + t * 3 * D + g * HEAD;
            float slope = exp2f(-8.0f * (g + 1) / heads), top = -INFINITY, sum = 0;
            for (int s = 0; s < S; s++) {
                w[s] = dot(q, k0 + (size_t)s * D + g * HEAD, HEAD) / 8 - slope * abs(past + t - s);
                if (w[s] > top) top = w[s];
            }
            for (int s = 0; s < S; s++) sum += w[s] = w[s] - top < -40 ? 0 : expf(w[s] - top);
            v4 o[HEAD / 4] = {0};
            for (int s = 0; s < S; s++) {
                if (w[s] == 0) continue;
                float p = w[s] / sum;
                const v4 *v = (const v4 *)(v0 + (size_t)s * D + g * HEAD);
                for (int i = 0; i < HEAD / 4; i++) o[i] += v[i] * p;
            }
            memcpy(mix + t * D + g * HEAD, o, sizeof o);
        }
    c->end += T;
    c->filled = S < c->L ? S : c->L;

    linear(&m->o, mix, T, n);
    for (int i = 0; i < T * D; i++) x[i] += n[i];
    norm(&m->n2, x, T, D, n);
    linear(&m->a, n, T, h);
    gelu(h, T * 4 * D);
    linear(&m->b, h, T, n);
    for (int i = 0; i < T * D; i++) x[i] += n[i];
}

void network_run(const Network *n, NetworkState *s, const float *rows, const float *cond, float *out) {
    float x[T0 * D0], s0[T0 * D0], y[T1 * D1], s1[T1 * D1], z[D2], t[T0 * D0 > T1 * D1 ? T0 * D0 : T1 * D1];

    linear(&n->inp, rows, T0, x);
    for (int i = 0; i < T0 * D0; i++) x[i] += n->pos0[i];
    for (int i = 0; i < 2; i++) conv(&n->c[i], x, s->last[i]);
    memcpy(s0, x, sizeof x);

    linear(&n->d1, x, T1, y); /* 5 steps of 1 ms become one of 5 ms */
    linear(&n->cin1, cond, 1, t);
    for (int i = 0; i < T1 * D1; i++) y[i] += t[i % D1] + n->pos1[i];
    attention(&n->a1[0], y, T1, &s->a1[0]);
    memcpy(s1, y, sizeof y);

    linear(&n->d2, y, 1, z);
    linear(&n->cin2, cond, 1, t);
    for (int i = 0; i < D2; i++) z[i] += t[i];
    for (int i = 0; i < 2; i++) attention(&n->a2[i], z, 1, &s->a2[i]);

    linear(&n->u2, z, 1, y);
    for (int i = 0; i < T1 * D1; i++) y[i] += s1[i];
    attention(&n->a1[1], y, T1, &s->a1[1]);
    linear(&n->u1, y, T1, x);
    for (int i = 0; i < T0 * D0; i++) x[i] += s0[i];
    for (int i = 2; i < 4; i++) conv(&n->c[i], x, s->last[i]);
    norm(&n->norm, x, T0, D0, t);
    linear(&n->head, t, T0, out);
}

/* -------------------------------------------------------------------------------------
 * Weights and state
 * ------------------------------------------------------------------------------------- */
typedef struct {
    const uint8_t *at, *end;
    int ok;
} Reader;

static void take(Reader *r, void *out, size_t size) {
    if (!r->ok || (size_t)(r->end - r->at) < size) r->ok = 0, memset(out, 0, size);
    else memcpy(out, r->at, size), r->at += size;
}

static float *floats(Reader *r, int n) {
    float *x = malloc(sizeof(float) * n);
    take(r, x, sizeof(float) * n);
    return x;
}

static Norm read_norm(Reader *r, int D) {
    Norm n;
    n.w = floats(r, D), n.b = floats(r, D);
    return n;
}

static float half(uint16_t h) {
    float v = ldexpf((h & 1023) + (h & 0x7c00 ? 1024 : 0), (h & 0x7c00 ? h >> 10 & 31 : 1) - 25);
    return h & 0x8000 ? -v : v;
}

/* int32 bits (4 or 8) and group; one float16 scale for every `group` inputs of each output;
 * out biases; then out x in integers, two to a byte (low half first) when they have 4 bits. */
static Linear read_linear(Reader *r, int in, int out) {
    Linear l = {in, out, (out + PANEL - 1) / PANEL, NULL, NULL};
    int32_t how[2];
    take(r, how, sizeof how);
    l.b = calloc((size_t)l.panels * PANEL, sizeof(float));
    l.w = calloc((size_t)l.panels * PANEL * in, sizeof(float));
    int bits = how[0], group = how[1];
    if ((bits != 4 && bits != 8) || group < 1) r->ok = 0;
    if (!r->ok) return l;
    int groups = (in + group - 1) / group, size = (in * bits + 7) / 8;
    uint16_t *scale = malloc(sizeof(uint16_t) * groups * out);
    uint8_t *row = malloc(size);
    take(r, scale, sizeof(uint16_t) * groups * out);
    take(r, l.b, sizeof(float) * out);
    for (int o = 0; o < out; o++) {
        float *w = l.w + (size_t)(o / PANEL) * in * PANEL + o % PANEL, s = 0;
        take(r, row, size);
        for (int i = 0; i < in; i++) {
            if (i % group == 0) s = half(scale[o * groups + i / group]);
            int q = bits == 8 ? (int8_t)row[i] : ((row[i / 2] >> (i & 1) * 4 & 15) ^ 8) - 8;
            w[(size_t)i * PANEL] = s * q;
        }
    }
    free(scale), free(row);
    return l;
}

static Attention read_attention(Reader *r, int D) {
    Attention a;
    a.n1 = read_norm(r, D), a.n2 = read_norm(r, D);
    a.qkv = read_linear(r, D, 3 * D), a.o = read_linear(r, D, D);
    a.a = read_linear(r, D, 4 * D), a.b = read_linear(r, 4 * D, D);
    return a;
}

Network *network_load(const uint8_t **at, const uint8_t *end, int blk) {
    Reader r = {*at, end, 1};
    Network *n = calloc(1, sizeof *n);
    int cond = 20 * blk + 2;
    for (int i = 0; i < GELU_STEPS + 2; i++) phi[i] = (float)(0.5 * erfc(-(i * 12.0 / GELU_STEPS - 6) / sqrt(2)));
    n->blk = blk;
    n->pos0 = floats(&r, T0 * D0), n->pos1 = floats(&r, T1 * D1);
    n->inp = read_linear(&r, 4 * blk, D0);
    n->cin1 = read_linear(&r, cond, D1), n->cin2 = read_linear(&r, cond, D2);
    for (int i = 0; i < 4; i++) {
        n->c[i].norm = read_norm(&r, D0);
        n->c[i].a = read_linear(&r, 2 * D0, 2 * D0), n->c[i].b = read_linear(&r, 2 * D0, D0);
    }
    for (int i = 0; i < 2; i++) n->a1[i] = read_attention(&r, D1);
    for (int i = 0; i < 2; i++) n->a2[i] = read_attention(&r, D2);
    n->d1 = read_linear(&r, D0 * T0 / T1, D1), n->d2 = read_linear(&r, D1 * T1, D2);
    n->u2 = read_linear(&r, D2, D1 * T1), n->u1 = read_linear(&r, D1, D0 * T0 / T1);
    n->norm = read_norm(&r, D0);
    n->head = read_linear(&r, D0, blk);
    *at = r.at;
    if (r.ok) return n;
    network_free(n);
    return NULL;
}

void network_free(Network *n) {
    if (!n) return;
    Linear *l[] = {&n->inp, &n->cin1, &n->cin2, &n->d1, &n->d2, &n->u2, &n->u1, &n->head};
    for (size_t i = 0; i < sizeof l / sizeof *l; i++) free(l[i]->w), free(l[i]->b);
    for (int i = 0; i < 4; i++) {
        Conv *c = &n->c[i];
        free(c->norm.w), free(c->norm.b), free(c->a.w), free(c->a.b), free(c->b.w), free(c->b.b);
        Attention *a = i < 2 ? &n->a1[i] : &n->a2[i - 2];
        Linear *m[] = {&a->qkv, &a->o, &a->a, &a->b};
        for (int j = 0; j < 4; j++) free(m[j]->w), free(m[j]->b);
        free(a->n1.w), free(a->n1.b), free(a->n2.w), free(a->n2.b);
    }
    free(n->pos0), free(n->pos1), free(n->norm.w), free(n->norm.b), free(n);
}

static Cache cache(int D, int L, int T) {
    Cache c = {D, L, L + 25 * T, 0, 0, NULL, NULL}; /* moved every 25 frames */
    c.k = calloc((size_t)c.cap * D, sizeof(float));
    c.v = calloc((size_t)c.cap * D, sizeof(float));
    return c;
}

NetworkState *network_start(void) {
    NetworkState *s = calloc(1, sizeof *s);
    for (int i = 0; i < 2; i++) s->a1[i] = cache(D1, L1, T1), s->a2[i] = cache(D2, L2, 1);
    return s;
}

void network_stop(NetworkState *s) {
    if (!s) return;
    for (int i = 0; i < 2; i++) free(s->a1[i].k), free(s->a1[i].v), free(s->a2[i].k), free(s->a2[i].v);
    free(s);
}
