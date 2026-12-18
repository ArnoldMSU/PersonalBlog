/* MDCT-domain LPC with ear-shaped bins: the best coder of the write-up at 8-16 kbps, 16 kHz.
 *
 * A C port of codecflow's DCTLPC with the ear options on (compand 16, bark 1, mask 0.5),
 * frame by frame instead of the whole clip at once, with the same numbers. Each 20 ms
 * frame of N = 320 samples:
 *
 *   1. MDCT of the 2N samples around it (sine window, 50 % overlap): X_k, k < N.
 *   2. The LPC envelope E_k (envelope.c), 30 bits.
 *   3. U = X / E is flat. One gain per quarter of the band (4 x 5 bits, log scale) fixes
 *      what the LPC fit misses: G_k = gain of k's band.
 *   4. Bits per bin by water-filling, from numbers the decoder also has:
 *          level_k = 1.6 log2 w_k + log2 (dz/df)_k + 0.5 log2 (w_k / sqrt M_k),
 *      w = E G / mean(g), dz/df the Bark density (high bins are a small part of a
 *      critical band), M the masking curve of w^2 (spread over Bark, -25 dB per Bark
 *      down, -10 dB per Bark up). bits_k = clip(round(level_k - theta), 0, 6), theta by
 *      bisection so the bins fit the frame's budget.
 *   5. U_k / G_k is quantized with bits_k bits: mu-law (mu = 16) for 2 bits and more,
 *      plain midrise for 1 bit. Bins with no bits are filled with noise at the
 *      envelope's level (0.5 E G).
 *
 * Frame layout: LSF 10+10+10 | 4 gains x 5 | bins in order, bits_k each.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "bits.h"
#include "codec.h"
#include "envelope.h"
#include "fft.h"

#define BANDS 4
#define GAIN_BITS 5
#define MAX_BITS 6
#define SHAPE 1.6
#define COMPAND 16.0
#define BARK 1.0
#define MASK 0.5
#define NOISE_FILL 0.5

int bins_noise = 1; /* 0: no noise in empty bins (only for the parity check) */

/* Optimal uniform step for a unit-variance Gaussian at b bits (Max 1960). */
static const double GAUSS_STEP[MAX_BITS + 1] = {0, 1.596, 0.996, 0.586, 0.335, 0.188, 0.104};

typedef struct {
    Codec base;
    int N, budget;
    Envelope env;
    double *win;
    DCT4 *dct;
    double log_gain[1 << GAIN_BITS], gain[1 << GAIN_BITS];
    double *log_density; /* log2 of the Bark density per bin */
    double *spread;      /* N x N: masking of bin t by bin m, row m */
    uint64_t rng;
    /* streams */
    double *prev_in, *overlap, *last_X;
    /* scratch */
    double *raw, *X, *E, *w, *level, *y;
    int *bits;
} Bins;

/* -------------------------------------------------------------------------------------
 * Quantizers
 * ------------------------------------------------------------------------------------- */
static int midrise_index(double u, int bits, double step) {
    int top = 1 << (bits - 1);
    double i = floor(u / step);
    if (i < -top) i = -top;
    if (i > top - 1) i = top - 1;
    return (int)i + top;
}

static double midrise_level(int index, int bits, double step) {
    return (index - (1 << (bits - 1)) + 0.5) * step;
}

static double sign(double v) { return (v > 0) - (v < 0); }

static double span_of(int b) { return 1.5 * (1 << (b - 1)) * GAUSS_STEP[b]; }

/* Index of u with b bits: mu-law on [-span, span] for b > 1, midrise for b = 1. */
static int bin_index(double u, int b) {
    if (b == 1) return midrise_index(u, 1, GAUSS_STEP[1]);
    double span = span_of(b), m = fabs(u) / span;
    double c = sign(u) * log1p(COMPAND * (m > 1 ? 1 : m)) / log1p(COMPAND);
    return midrise_index(c, b, 1.0 / (1 << (b - 1)));
}

static double bin_level(int index, int b) {
    if (b == 1) return midrise_level(index, 1, GAUSS_STEP[1]);
    double c = midrise_level(index, b, 1.0 / (1 << (b - 1)));
    return sign(c) * span_of(b) * expm1(fabs(c) * log1p(COMPAND)) / COMPAND;
}

static int gain_index(const Bins *s, double v) {
    double lv = log(v < 1e-12 ? 1e-12 : v);
    int best = 0;
    for (int i = 1; i < (1 << GAIN_BITS); i++)
        if (fabs(lv - s->log_gain[i]) < fabs(lv - s->log_gain[best])) best = i;
    return best;
}

static double gaussian(Bins *s) { /* xorshift64 + Box-Muller */
    double u[2];
    for (int i = 0; i < 2; i++) {
        s->rng ^= s->rng << 13, s->rng ^= s->rng >> 7, s->rng ^= s->rng << 17;
        u[i] = ((s->rng >> 11) + 0.5) / 9007199254740992.0;
    }
    return sqrt(-2 * log(u[0])) * cos(2 * M_PI * u[1]);
}

/* -------------------------------------------------------------------------------------
 * Bits per bin (both sides): ear-weighted water-filling
 * ------------------------------------------------------------------------------------- */
static double bark(double f) { return 13 * atan(0.00076 * f) + 3.5 * atan((f / 7500) * (f / 7500)); }

/* w = E G / mean(g) -> bits per bin. */
static void alloc(Bins *s, const double *w, int *bits) {
    int N = s->N;
    double *level = s->level, *M = s->y;
    for (int t = 0; t < N; t++) M[t] = 0;
    for (int m = 0; m < N; m++) { /* masking curve: w^2 spread over Bark */
        double p = w[m] * w[m];
        const double *row = s->spread + (size_t)m * N;
        for (int t = 0; t < N; t++) M[t] += p * row[t];
    }
    double mean = 0;
    for (int t = 0; t < N; t++) mean += M[t];
    mean /= N;
    double lo = INFINITY, hi = -INFINITY;
    for (int k = 0; k < N; k++) {
        level[k] = SHAPE * log2(w[k]) + BARK * s->log_density[k] + MASK * log2(w[k] / sqrt(M[k] / mean));
        lo = fmin(lo, level[k]), hi = fmax(hi, level[k]);
    }
    lo -= MAX_BITS + 1, hi += 1;
    for (int it = 0; it < 40; it++) {
        double th = (lo + hi) / 2;
        int cost = 0;
        for (int k = 0; k < N; k++) cost += (int)fmin(fmax(nearbyint(level[k] - th), 0), MAX_BITS);
        if (cost > s->budget) lo = th;
        else hi = th;
    }
    for (int k = 0; k < N; k++) bits[k] = (int)fmin(fmax(nearbyint(level[k] - hi), 0), MAX_BITS);
}

/* E (from the LSF indices) and per-bin gain G for the decoder's view of a frame. */
static void frame_shape(Bins *s, const int *lsf, const int *gi, double *G) {
    double a[ENV_MAX_ORDER], gmean = 0;
    envelope_decode(&s->env, lsf, a);
    envelope_curve(&s->env, a, s->E);
    for (int j = 0; j < BANDS; j++) gmean += s->gain[gi[j]];
    gmean /= BANDS;
    for (int k = 0; k < s->N; k++) {
        G[k] = s->gain[gi[k * BANDS / s->N]];
        s->w[k] = s->E[k] * G[k] / gmean;
    }
    alloc(s, s->w, s->bits);
}

/* -------------------------------------------------------------------------------------
 * Codec interface
 * ------------------------------------------------------------------------------------- */
static int bins_encode(Codec *c, const float *pcm, uint8_t *out) {
    Bins *s = (Bins *)c;
    int N = s->N, P = 2 * N;
    for (int n = 0; n < N; n++) s->raw[n] = s->prev_in[n], s->raw[N + n] = pcm[n];
    for (int n = 0; n < N; n++) s->prev_in[n] = pcm[n];

    double k[ENV_MAX_ORDER], G[1024];
    int lsf[ENV_MAX_PARTS], gi[BANDS];
    for (int n = 0; n < P; n++) s->y[n] = s->raw[n] * s->win[n];
    envelope_analyze(&s->env, s->y, k);
    mdct_forward(s->dct, s->y, s->X);
    envelope_encode(&s->env, k, lsf);

    double a[ENV_MAX_ORDER]; /* band gains of U = X / E, with the decoder's E */
    envelope_decode(&s->env, lsf, a);
    envelope_curve(&s->env, a, s->E);
    for (int j = 0; j < BANDS; j++) {
        double e = 0;
        int lo = j * N / BANDS, hi = (j + 1) * N / BANDS;
        for (int i = lo; i < hi; i++) e += (s->X[i] / s->E[i]) * (s->X[i] / s->E[i]);
        gi[j] = gain_index(s, sqrt(e / (hi - lo)) + 1e-9);
    }
    frame_shape(s, lsf, gi, G);

    BitWriter w = {out, 0};
    for (int i = 0; i < s->env.parts; i++) bits_put(&w, lsf[i], ENV_PART_BITS);
    for (int j = 0; j < BANDS; j++) bits_put(&w, gi[j], GAIN_BITS);
    for (int i = 0; i < N; i++)
        if (s->bits[i]) bits_put(&w, bin_index(s->X[i] / s->E[i] / G[i], s->bits[i]), s->bits[i]);
    return bits_bytes(&w);
}

static void bins_decode(Codec *c, const uint8_t *in, int size, float *pcm) {
    Bins *s = (Bins *)c;
    int N = s->N;
    if (in && size > 0) {
        BitReader r = {in, 0, size * 8};
        int lsf[ENV_MAX_PARTS], gi[BANDS];
        double G[1024];
        for (int i = 0; i < s->env.parts; i++) lsf[i] = (int)bits_get(&r, ENV_PART_BITS);
        for (int j = 0; j < BANDS; j++) gi[j] = (int)bits_get(&r, GAIN_BITS);
        frame_shape(s, lsf, gi, G);
        for (int i = 0; i < N; i++) {
            int b = s->bits[i];
            double u = b ? bin_level((int)bits_get(&r, b), b) : (bins_noise ? NOISE_FILL * gaussian(s) : 0);
            s->last_X[i] = G[i] * s->E[i] * u;
        }
    } else { /* lost: the last spectrum, fading */
        for (int k = 0; k < N; k++) s->last_X[k] *= 0.5;
    }
    mdct_transpose(s->dct, s->last_X, s->y);
    for (int n = 0; n < 2 * N; n++) s->y[n] *= s->win[n];
    for (int n = 0; n < N; n++) {
        pcm[n] = (float)(s->overlap[n] + s->y[n]);
        s->overlap[n] = s->y[N + n];
    }
}

static void bins_destroy(Codec *c) {
    Bins *s = (Bins *)c;
    dct4_destroy(s->dct);
    double *bufs[] = {s->win, s->log_density, s->spread, s->prev_in, s->overlap, s->last_X,
                      s->raw, s->X, s->E, s->w, s->level, s->y};
    for (size_t i = 0; i < sizeof bufs / sizeof *bufs; i++) free(bufs[i]);
    free(s->bits);
    free(s);
}

Codec *bins_create(int rate, int bps) {
    if (rate != 16000) return NULL; /* the trained tables here are for 16 kHz */
    Bins *s = calloc(1, sizeof *s);
    int N = 320, P = 2 * N;
    s->N = N;
    envelope_init(&s->env, N, rate);
    s->budget = (int)((long)bps * N / rate) - (s->env.bits + BANDS * GAIN_BITS);
    s->rng = 0x9e3779b97f4a7c15ull;

    int n_gain = 1 << GAIN_BITS; /* log-uniform on [1e-5, 10], as torch.linspace */
    double lo = log(1e-5), hi = log(10.0), step = (hi - lo) / (n_gain - 1);
    for (int i = 0; i < n_gain; i++) {
        s->log_gain[i] = i < n_gain / 2 ? lo + step * i : hi - step * (n_gain - 1 - i);
        s->gain[i] = exp(s->log_gain[i]);
    }

    s->win = malloc(sizeof(double) * P);
    for (int n = 0; n < P; n++) s->win[n] = sin(M_PI * (n + 0.5) / P);
    s->dct = dct4_create(N);

    /* Bark density dz/df at the bin centres, normalized to mean 1, and the spreading
     * of masking between bins */
    double df = (double)rate / (2 * N), mean = 0, z[1024];
    s->log_density = malloc(sizeof(double) * N);
    for (int k = 0; k < N; k++) {
        double f = (k + 0.5) * df;
        s->log_density[k] = (bark(f + df / 2) - bark(f - df / 2)) / df;
        mean += s->log_density[k];
        z[k] = bark(f);
    }
    for (int k = 0; k < N; k++) s->log_density[k] = log2(s->log_density[k] / (mean / N));
    s->spread = malloc(sizeof(double) * N * N);
    for (int m = 0; m < N; m++)
        for (int t = 0; t < N; t++) {
            double dz = z[t] - z[m], att = dz >= 0 ? -10.0 * dz : 25.0 * dz;
            s->spread[(size_t)m * N + t] = pow(10, att / 10);
        }

    s->prev_in = calloc(N, sizeof(double));
    s->overlap = calloc(N, sizeof(double));
    s->last_X = calloc(N, sizeof(double));
    s->raw = calloc(P, sizeof(double));
    s->X = calloc(N, sizeof(double));
    s->E = calloc(N, sizeof(double));
    s->w = calloc(N, sizeof(double));
    s->level = calloc(N, sizeof(double));
    s->y = calloc(P, sizeof(double));
    s->bits = calloc(N, sizeof(int));

    Codec *c = &s->base;
    c->kind = CODEC_BINS, c->rate = rate, c->bps = bps;
    c->frame = N, c->delay = N;
    c->max_bytes = (s->env.bits + BANDS * GAIN_BITS + s->budget + 7) / 8;
    c->encode = bins_encode, c->decode = bins_decode, c->destroy = bins_destroy;
    return c;
}
